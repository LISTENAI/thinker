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

# Pure-Python port of MiniMalloc's solver (solver.h/.cc).

import sys as _sys
import threading
import time
from functools import cmp_to_key

from ._core import Solution
from ._sweep import _Partition, _sweep

# The DFS search recurses once per placed buffer, so the recursion depth scales
# with the number of buffers (hundreds for large graphs).  CPython's default
# recursion limit (1000) is far too small, and deep recursion on the default C
# stack segfaults (Python 3.10 consumes ~1KB of C stack per frame).  To match the
# C++ solver, the search runs in a dedicated thread with a large C stack and a
# raised recursion limit.  See Solver.solve().
_SOLVER_STACK_SIZE = 256 * 1024 * 1024  # 256 MiB of C stack for the solver thread
_SOLVER_RECURSION_LIMIT = 1 << 20  # ~1M frames, far more than any real graph

# Status codes mirror the C++ StatusCode enum.
K_OK = 0
K_NOT_FOUND = 1
K_ABORTED = 2
K_DEADLINE_EXCEEDED = 3

K_NO_OFFSET = -1

# Sentinel for "no node limit" (used outside the round-robin path).
K_NO_NODE_LIMIT = 1 << 62


class SolverParams(object):
    __slots__ = (
        "timeout", "canonical_only", "section_inference", "dynamic_ordering",
        "check_dominance", "unallocated_floor", "static_preordering",
        "dynamic_decomposition", "monotonic_floor", "hatless_pruning",
        "minimize_capacity", "preordering_heuristics",
    )

    def __init__(self):
        # Timeout in seconds; None means "no timeout".
        self.timeout = None
        self.canonical_only = True
        self.section_inference = True
        self.dynamic_ordering = True
        self.check_dominance = True
        self.unallocated_floor = True
        self.static_preordering = True
        self.dynamic_decomposition = True
        self.monotonic_floor = True
        self.hatless_pruning = True
        self.minimize_capacity = False
        self.preordering_heuristics = ["WAT", "TAW", "TWA"]


class _PreorderData(object):
    __slots__ = ("area", "lower", "overlaps", "sections", "size", "total",
                 "upper", "width", "buffer_idx")


class _OrderData(object):
    __slots__ = ("offset", "preorder_idx")

    def __init__(self, offset, preorder_idx):
        self.offset = offset
        self.preorder_idx = preorder_idx


class _OffsetChange(object):
    __slots__ = ("buffer_idx", "min_offset")

    def __init__(self, buffer_idx, min_offset):
        self.buffer_idx = buffer_idx
        self.min_offset = min_offset


class _SectionChange(object):
    __slots__ = ("section_idx", "floor")

    def __init__(self, section_idx, floor):
        self.section_idx = section_idx
        self.floor = floor


class _SectionData(object):
    __slots__ = ("floor", "total")

    def __init__(self):
        self.floor = 0
        self.total = 0


class PreorderingComparator(object):
    """Orders buffers by a heuristic string (e.g. 'WAT')."""

    def __init__(self, heuristic):
        self.heuristic = heuristic

    def __call__(self, a, b):
        for c in self.heuristic:
            if c == 'A' and a.area != b.area:
                return a.area > b.area
            if c == 'C' and a.sections != b.sections:
                return a.sections > b.sections
            if c == 'L' and a.lower != b.lower:
                return a.lower > b.lower
            if c == 'O' and a.overlaps != b.overlaps:
                return a.overlaps > b.overlaps
            if c == 'T' and a.total != b.total:
                return a.total > b.total
            if c == 'U' and a.upper != b.upper:
                return a.upper > b.upper
            if c == 'W' and a.width != b.width:
                return a.width > b.width
            if c == 'Z' and a.size != b.size:
                return a.size > b.size
        return a.buffer_idx < b.buffer_idx


class _SolverImpl(object):
    def __init__(self, params, start_time, problem, sweep_result, solver):
        self.params = params
        self.start_time = start_time
        self.problem = problem
        self.sweep_result = sweep_result
        self.solver = solver  # Solver owner (holds backtracks / cancelled flags)

        self.assignment = []
        self.solution = Solution()
        self.min_offsets = []
        self.section_data = []
        self.cuts = []
        self.nodes_remaining = K_NO_NODE_LIMIT

    # -- entry point --------------------------------------------------------
    def solve(self):
        if not self.problem.buffers:
            return self.solution
        num_buffers = len(self.problem.buffers)
        self.assignment = [K_NO_OFFSET] * num_buffers
        self.solution.offsets = [K_NO_OFFSET] * num_buffers
        self.solution.height = 0
        self.min_offsets = [0] * num_buffers
        self.section_data = [_SectionData() for _ in self.sweep_result.sections]

        for buffer_idx in range(num_buffers):
            buffer_data = self.sweep_result.buffer_data[buffer_idx]
            for section_span in buffer_data.section_spans:
                sec_lo, sec_hi = section_span.section_range
                win_lo, win_hi = section_span.window
                for s_idx in range(sec_lo, sec_hi):
                    self.section_data[s_idx].total += win_hi - win_lo
            buffer = self.problem.buffers[buffer_idx]
            if buffer.offset is not None:
                self.min_offsets[buffer_idx] = buffer.offset

        self.cuts = self.sweep_result.calculate_cuts()

        if len(self.params.preordering_heuristics) > 1:
            return self._round_robin()

        comparator = PreorderingComparator(self.params.preordering_heuristics[-1])
        for partition in self.sweep_result.partitions:
            status = self._sub_solve(partition, comparator)
            if status != K_OK:
                return None
        self._update_solution_height()
        return self.solution

    def _round_robin(self):
        node_limit = len(self.problem.buffers)
        status = K_OK
        while True:
            node_limit *= 2
            for heuristic in self.params.preordering_heuristics:
                comparator = PreorderingComparator(heuristic)
                self.nodes_remaining = node_limit
                status = K_OK
                for partition in self.sweep_result.partitions:
                    status = self._sub_solve(partition, comparator)
                    if status != K_OK:
                        if status == K_ABORTED:
                            break
                        return None
                if status == K_OK:
                    break
            if status == K_OK:
                break
        self._update_solution_height()
        return self.solution

    # -- per-partition search ----------------------------------------------
    def _sub_solve(self, partition, comparator):
        preordering = []
        for buffer_idx in partition.buffer_idxs:
            buffer = self.problem.buffers[buffer_idx]
            total = 0
            buffer_data = self.sweep_result.buffer_data[buffer_idx]
            section_spans = buffer_data.section_spans
            for section_span in section_spans:
                sec_lo, sec_hi = section_span.section_range
                for s_idx in range(sec_lo, sec_hi):
                    if self.section_data[s_idx].total > total:
                        total = self.section_data[s_idx].total
            sections = (section_spans[-1].section_range[1]
                        - section_spans[0].section_range[0])
            pd = _PreorderData()
            pd.area = buffer.area()
            pd.lower = buffer.lifespan.lower_
            pd.overlaps = len(buffer_data.overlaps)
            pd.sections = sections
            pd.size = buffer.size
            pd.total = total
            pd.upper = buffer.lifespan.upper_
            pd.width = buffer.lifespan.upper_ - buffer.lifespan.lower_
            pd.buffer_idx = buffer_idx
            preordering.append(pd)

        if self.params.static_preordering:
            preordering.sort(key=cmp_to_key(comparator))

        orig_ordering = [_OrderData(0, idx) for idx in range(len(preordering))]
        status = self._search_solutions(partition, comparator, preordering,
                                        orig_ordering, 0, 0)
        return status

    # -- section data helpers ----------------------------------------------
    def _update_section_data(self, affected_sections, buffer_idx):
        section_changes = []
        offset = self.assignment[buffer_idx]
        buffer_data = self.sweep_result.buffer_data[buffer_idx]
        for section_span in buffer_data.section_spans:
            sec_lo, sec_hi = section_span.section_range
            win_lo, win_hi = section_span.window
            height = offset + win_hi
            for s_idx in range(sec_lo, sec_hi):
                section_changes.append(
                    _SectionChange(s_idx, self.section_data[s_idx].floor))
                self.section_data[s_idx].floor = height
                self.section_data[s_idx].total -= win_hi - win_lo

        for s_idx in affected_sections:
            min_offset = None
            for other_idx in self.sweep_result.sections[s_idx]:
                if self.assignment[other_idx] == K_NO_OFFSET:
                    v = self.min_offsets[other_idx]
                    if min_offset is None or v < min_offset:
                        min_offset = v
            if min_offset is not None and self.section_data[s_idx].floor < min_offset:
                section_changes.append(
                    _SectionChange(s_idx, self.section_data[s_idx].floor))
                self.section_data[s_idx].floor = min_offset
        return section_changes

    def _restore_section_data(self, section_changes, buffer_idx):
        for c in reversed(section_changes):
            self.section_data[c.section_idx].floor = c.floor
        buffer_data = self.sweep_result.buffer_data[buffer_idx]
        for section_span in buffer_data.section_spans:
            sec_lo, sec_hi = section_span.section_range
            win_lo, win_hi = section_span.window
            for s_idx in range(sec_lo, sec_hi):
                self.section_data[s_idx].total += win_hi - win_lo

    # -- min-offset helpers ------------------------------------------------
    def _update_min_offsets(self, buffer_idx, affected_sections):
        hatless = True
        offset_changes = []
        fixed_offset_failure = False
        offset = self.assignment[buffer_idx]
        buffer_data = self.sweep_result.buffer_data

        for overlap in buffer_data[buffer_idx].overlaps:
            other_idx = overlap[0]
            if self.assignment[other_idx] != K_NO_OFFSET:
                continue
            hatless = False
            height = offset + overlap[1]
            if self.min_offsets[other_idx] >= height:
                continue
            offset_changes.append(
                _OffsetChange(other_idx, self.min_offsets[other_idx]))
            self.min_offsets[other_idx] = height

            other_buffer = self.problem.buffers[other_idx]
            diff = self.min_offsets[other_idx] % other_buffer.alignment
            if diff > 0:
                self.min_offsets[other_idx] += other_buffer.alignment - diff

            if other_buffer.offset is not None and \
                    self.min_offsets[other_idx] > other_buffer.offset:
                fixed_offset_failure = True

            if not self.params.unallocated_floor:
                continue
            other_buffer_data = buffer_data[other_idx]
            for section_span in other_buffer_data.section_spans:
                sec_lo, sec_hi = section_span.section_range
                for s_idx in range(sec_lo, sec_hi):
                    affected_sections.add(s_idx)

        if hatless:
            return None, False
        return offset_changes, fixed_offset_failure

    def _restore_min_offsets(self, offset_changes):
        for c in reversed(offset_changes):
            self.min_offsets[c.buffer_idx] = c.min_offset

    # -- consistency checks ------------------------------------------------
    def _check(self, partition, offset):
        sec_lo, sec_hi = partition.section_range
        for s_idx in range(sec_lo, sec_hi):
            floor = self.section_data[s_idx].floor
            total = self.section_data[s_idx].total
            if self.params.monotonic_floor:
                floor = max(offset, floor)
            if self.params.section_inference:
                floor += total
            if self.problem.capacity < floor:
                return False
        return True

    def _compute_ordering(self, preordering, orig_ordering):
        ordering = []
        for o in orig_ordering:
            buffer_idx = preordering[o.preorder_idx].buffer_idx
            if self.assignment[buffer_idx] != K_NO_OFFSET:
                continue
            ordering.append(_OrderData(self.min_offsets[buffer_idx],
                                       o.preorder_idx))
        if self.params.dynamic_ordering:
            ordering.sort(key=lambda o: (o.offset, o.preorder_idx))
        return ordering

    def _calc_min_height(self, preordering, ordering):
        min_height = None
        for o in ordering:
            buffer_idx = preordering[o.preorder_idx].buffer_idx
            buffer = self.problem.buffers[buffer_idx]
            h = o.offset + buffer.size
            if min_height is None or h < min_height:
                min_height = h
        return min_height

    # -- recursive DFS ------------------------------------------------------
    def _search_solutions(self, partition, comparator, preordering,
                          orig_ordering, min_offset, min_preorder_idx):
        if self.nodes_remaining <= 0:
            return K_ABORTED
        self.nodes_remaining -= 1
        if self.solver.cancelled or (
                self.params.timeout is not None and
                time.monotonic() - self.start_time > self.params.timeout):
            return K_DEADLINE_EXCEEDED

        ordering = self._compute_ordering(preordering, orig_ordering)
        if not ordering:
            for buffer_idx in partition.buffer_idxs:
                self.solution.offsets[buffer_idx] = self.assignment[buffer_idx]
            return K_OK

        min_height = self._calc_min_height(preordering, ordering)
        for o in ordering:
            offset = o.offset
            preorder_idx = o.preorder_idx
            buffer_idx = preordering[preorder_idx].buffer_idx

            if self.params.canonical_only:
                if offset < min_offset or \
                        (offset == min_offset and preorder_idx < min_preorder_idx):
                    continue
            if self.params.check_dominance:
                if offset >= min_height:
                    continue

            buffer = self.problem.buffers[buffer_idx]
            if buffer.offset is not None:
                if offset > buffer.offset:
                    continue

            self.assignment[buffer_idx] = offset
            affected_sections = set()
            offset_changes, fixed_offset_failure = self._update_min_offsets(
                buffer_idx, affected_sections)
            section_changes = self._update_section_data(affected_sections,
                                                        buffer_idx)

            status_code = K_NOT_FOUND
            if not fixed_offset_failure and self._check(partition, offset):
                if self.params.dynamic_decomposition:
                    status_code = self._dynamically_decompose(
                        partition, comparator, preordering, ordering,
                        offset, preorder_idx, buffer_idx)
                else:
                    status_code = self._search_solutions(
                        partition, comparator, preordering, ordering,
                        offset, preorder_idx)

            self._restore_section_data(section_changes, buffer_idx)
            if offset_changes is not None:
                self._restore_min_offsets(offset_changes)
            self.assignment[buffer_idx] = K_NO_OFFSET

            if status_code != K_NOT_FOUND:
                return status_code
            if offset_changes is None and self.params.hatless_pruning:
                break

        self.solver.backtracks += 1
        return K_NOT_FOUND

    def _dynamically_decompose(self, partition, comparator, preordering,
                               orig_ordering, min_offset, min_preorder_idx,
                               buffer_idx):
        self.solution.offsets[buffer_idx] = self.assignment[buffer_idx]

        buffer_data = self.sweep_result.buffer_data[buffer_idx]
        section_spans = buffer_data.section_spans
        front = section_spans[0].section_range
        back = section_spans[-1].section_range

        cutpoints = [partition.section_range[0]]
        for s_idx in range(front[0], back[1] - 1):
            self.cuts[s_idx] -= 1
            if self.cuts[s_idx] == 0:
                cutpoints.append(s_idx + 1)

        status_code = K_OK
        if len(cutpoints) == 1:
            status_code = self._search_solutions(
                partition, comparator, preordering, orig_ordering,
                min_offset, min_preorder_idx)
        else:
            cutpoints.append(partition.section_range[1])
            for c_idx in range(1, len(cutpoints)):
                section_range = (cutpoints[c_idx - 1], cutpoints[c_idx])
                buffer_idxs = []
                for other_idx in partition.buffer_idxs:
                    if self.assignment[other_idx] != K_NO_OFFSET:
                        continue
                    other_data = self.sweep_result.buffer_data[other_idx]
                    other_range = (
                        other_data.section_spans[0].section_range[0],
                        other_data.section_spans[-1].section_range[1],
                    )
                    if not (other_range[1] <= section_range[0] or
                            section_range[1] <= other_range[0]):
                        buffer_idxs.append(other_idx)
                if not buffer_idxs:
                    continue
                sub_partition = _Partition(buffer_idxs, section_range)
                status = self._sub_solve(sub_partition, comparator)
                if status != K_OK:
                    status_code = status
                    break

        for s_idx in range(front[0], back[1] - 1):
            self.cuts[s_idx] += 1
        return status_code

    def _update_solution_height(self):
        for buffer_idx in range(len(self.problem.buffers)):
            size = self.problem.buffers[buffer_idx].size
            off = self.solution.offsets[buffer_idx]
            height = size + off
            if height > self.solution.height:
                self.solution.height = height


class Solver(object):
    def __init__(self, params=None):
        self.params = params if params is not None else SolverParams()
        self.backtracks = 0
        self.cancelled = False

    def solve(self, problem):
        """Return a Solution, or None if no feasible allocation was found."""
        self.backtracks = 0
        self.cancelled = False

        # Run the recursive search in a thread with a large C stack, mirroring
        # the C++ solver's ability to recurse as deep as the buffer count.
        result = {}

        def _run():
            if _sys.getrecursionlimit() < _SOLVER_RECURSION_LIMIT:
                _sys.setrecursionlimit(_SOLVER_RECURSION_LIMIT)
            try:
                result["solution"] = self._solve_with_start_time(
                    problem, time.monotonic())
            except BaseException as exc:  # noqa: BLE001 - propagate verbatim
                result["error"] = exc

        threading.stack_size(_SOLVER_STACK_SIZE)
        thread = threading.Thread(target=_run)
        thread.start()
        thread.join()
        if "error" in result:
            raise result["error"]
        return result["solution"]

    def get_backtracks(self):
        return self.backtracks

    def cancel(self):
        self.cancelled = True

    def _solve_with_start_time(self, problem, start_time):
        sweep_result = _sweep(problem)
        if not self.params.minimize_capacity:
            impl = _SolverImpl(self.params, start_time, problem, sweep_result, self)
            return impl.solve()

        # Binary search the minimum viable capacity.
        problem_bs = type(problem)(problem.buffers, problem.capacity)
        solution = None
        lo_capacity = 0
        hi_capacity = problem.capacity
        while lo_capacity <= hi_capacity:
            mid_capacity = (lo_capacity + hi_capacity) // 2
            problem_bs.capacity = mid_capacity
            impl = _SolverImpl(self.params, start_time, problem_bs,
                               sweep_result, self)
            solution_bs = impl.solve()
            if solution_bs is None:
                lo_capacity = mid_capacity + 1
            else:
                solution = solution_bs
                hi_capacity = solution.height - 1
        return solution
