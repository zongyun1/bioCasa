"""Fingertip paths that open or close a hinged or sliding part."""
import numpy as np
from ..utils.sim import frame_from


def rot(axis, g):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(g) * K + (1 - np.cos(g)) * K @ K


def fingers_path(p, mode, q0, q1, h, n=24, tilt=0., flip=1, side=0.):
    """Fingertip poses that drive the panel from q0 to q1. Returns approach poses and contact poses."""
    qs = np.linspace(q0, q1, n)
    if p.hinge:
        L = p.up[0]
        if mode == "close":
            rho = .88 * L if L < .45 else .8 * L
            off = p.surface(rho, h, 1)
            if off is None:
                return None
            R = frame_from(rot(p.a, tilt) @ -p.n, flip * p.a)
            f = lambda q: (p.point(q, rho, h, off + .012)[0], R)
            P, _, nn = p.point(q0, rho, h, off + .07)
            app = [(P - .10 * R[:, 2], R), (P, R)]
        else:
            # true edge of the panel at this height; a handle lip may stick out further elsewhere
            edge = next((x for x in np.arange(L - .002, .3 * L, -.004) if p.surface(x, h, -1) is not None), None)
            if edge is None:
                return None
            rho = edge - .032
            off = p.surface(rho, h, -1)
            if off is None:
                return None
            def f(q):
                P, _, _ = p.point(q, rho, h, off - .016)
                _, r, _ = p.point(.6 * q, rho, h, 0)
                return P, frame_from(rot(p.a, .4 * tilt) @ -r, flip * p.a)
            P, r, nn = p.point(q0, L + .10, h, off - .02)
            R = f(q0)[1]
            app = [(P + .02 * nn, R), (p.point(q0, L + .02, h, off - .02)[0], R)]
    else:
        mid = (p.lo + p.up) / 2
        if mode == "close":
            mid = mid + np.array([side * (p.up[0] - p.lo[0]) / 2, 0, 0])      # beside the handle
        off = p.surface(mid[0], h, 1)
        if off is None:
            return None
        if mode == "close":
            R = frame_from(-p.n, flip * p.r)
            f = lambda q: (p.point(q, mid[0], h, off + .004)[0], R)
            app = [(p.point(q0, mid[0], h, off + .10)[0], R)]
        else:
            R = frame_from(-p.n, flip * p.a)
            f = lambda q: (p.point(q, mid[0], h, off - .028)[0], R)
            app = [(p.point(q0, mid[0], h, off + .10)[0], R)]
    return app, [f(q) for q in qs]
