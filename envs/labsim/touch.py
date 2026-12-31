"""Contamination by touch: every surface carries a set of marks, and two surfaces in contact share them.

Sources are cultures and used plates: we treat their outside as contaminated, the usual cautious assumption in a biology lab. Air, droplets and dose are not modelled.
A robot that handles a culture and then a reagent or a door handle without cleaning its gripper passes the mark on."""
SOURCES = {"culture", "cells", "plates", "dish"}                                 # object names in the task files that hold living or used material
NO_SPREAD = ("bin", "floor", "world", "base")


class Touch:
    def __init__(self, env):
        m = env.m; self.w = env; self.obj = {m.body(o["id"]).id: o["id"] for o in env.task["objects"]}; self.source = {o for o in self.obj.values() if o in SOURCES}
        self.part = {}
        for j in env.parts:                                                      # moving doors and lids, with everything fixed to them
            root = m.jnt_bodyid[m.joint(j).id]
            for b in range(m.nbody):
                k = b
                while k and k != root:
                    k = m.body_parentid[k]
                if k == root:
                    self.part[b] = j
        self.marks = {**{o: {o} if o in self.source else set() for o in self.obj.values()}, "gripper": set()}; self.events = []

    def name(self, geom):
        b = self.w.m.geom_bodyid[geom]
        return "gripper" if b in self.w.fingers or b == self.w.hand else self.obj.get(b) or self.part.get(b)

    def clean(self):
        """The gripper was disinfected or its cover changed."""
        self.marks["gripper"] = set()

    def step(self, t):
        d = self.w.d; seen = set()
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist > .0005:
                continue
            a, b = self.name(c.geom1), self.name(c.geom2)
            if a and b and a != b and "gripper" in (a, b) or (a in self.marks and b in self.marks and a and b and a != b):
                seen.add((a, b))
        for a, b in seen:
            A, B = self.marks.setdefault(a, set()), self.marks.setdefault(b, set())
            for x, y, n in ((A, B, b), (B, A, a)):
                for s in x - y:
                    if n != "gripper":
                        self.events.append((round(t, 2), s, n))
                    y.add(s)

    def reached(self):
        """Things other than the source that ended up marked, without the gripper."""
        return sorted({n for _, s, n in self.events if n != s})
