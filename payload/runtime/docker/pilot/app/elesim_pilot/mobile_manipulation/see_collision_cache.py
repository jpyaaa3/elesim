"""Exact memoization during one SEE search; execution uses fresh certificates."""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import cached_property

import numpy as np

from elesim_pilot.reconstruction.scan_collision import ScanCollision


def array_key(value):
    a = np.asarray(value)
    return a.dtype.str, a.shape, a.tobytes()


def _memoize_vectors(method, limit, results=None):
    if results is None:
        results = {}

    def lookup(*vectors, **options):
        key = tuple(map(array_key, vectors)), tuple(sorted(options.items()))
        if key not in results:
            if len(results) >= limit:
                results.clear()
            results[key] = method(*vectors, **options)
        return results[key]
    return lookup


_active = ContextVar('see_search_collision_cache', default=None)


class SearchCollisionCache:
    def __init__(self, planner):
        self.planner = planner
        # Only the search's private copy receives memoized methods. Link geometry
        # and tracking uncertainty are fixed for the lifetime of this planner.
        parent = self.current(planner)
        if parent is None:
            self.arm = copy(planner.ports.arm)
            self.arm.link_poses = _memoize_vectors(self.arm.link_poses, 2048)
            self.segment_results = {}
            self.checkers = {}
            self.arm.certify_segment = _memoize_vectors(self.arm.certify_segment, 512, self.segment_results)
        else:
            # A checker is keyed by the exact base transform and tree. Route
            # objects carry pass-specific parking annotations and stay local.
            self.arm = parent.arm
            self.segment_results = parent.segment_results
            self.checkers = parent.checkers
        self.routes = {}
        self.walking_envelopes = {}

    @cached_property
    def arm_timing(self):
        return self.planner._read_ideal_timing()

    @classmethod
    @contextmanager
    def scope(cls, planner):
        cache = cls(planner)
        token = _active.set(cache)
        try:
            yield cache
        finally:
            _active.reset(token)

    @staticmethod
    def current(planner):
        cache = _active.get()
        return cache if cache is not None and cache.planner is planner else None

    def remember_segment(self, start, goal, certificate):
        # Only for the default check budget, and only inside this search.
        self.segment_results[((array_key(start), array_key(goal)), ())] = certificate

    def checker(self, base):
        surfaces = self.planner.ports.collision
        key = array_key(base), surfaces.tree
        if key not in self.checkers:
            if len(self.checkers) >= 16:
                self.checkers.clear()
            checker = ScanCollision(self.arm, base, reserve_tracking=True)
            checker.cloud, checker.tree = surfaces.cloud, surfaces.tree
            for method in ('_centers', '_gaps', 'configuration_free', 'certify_segment'):
                setattr(checker, method, _memoize_vectors(getattr(checker, method), 512))
            self.checkers[key] = checker
        return self.checkers[key]

    def route_key(self, base, q, snapshot, direct_only, return_via):
        planner = self.planner
        body = snapshot['base']
        return (array_key(base), array_key(q), array_key(snapshot['joint']['q']),
                array_key(snapshot['pose']), array_key(body['pos']), array_key(body['rpy']),
                array_key(planner.collision_checker.base), planner.ports.grid.revision,
                planner.ports.collision.tree, direct_only,
                None if return_via is None else array_key(return_via))
