"""Item names -> the names of one particular laboratory. "<item>/<site>" is looked up in whatever lab is loaded; "<item>@<other item>/<site>"
picks the one closest to another item. This is what lets one task run in every layout."""
ALIAS = dict(centrifuge="eppendorf-5810r-centrifuge", shaker="qinstruments-bioshake-3000t", fridge="fms-explosion-proof-cold-storage", incubator="thermo-heracell-vios-160i",
             freezer="ult-80c-freezer", thermocycler="biorad-cfx96-touch", hotplate="ika-heidolph-hotplate", hood="biosafety_cabinet")



class Resolver:
    """Turns item names into this lab's own names. pos: site name -> xyz."""

    def __init__(self, info, pos):
        self.T, self.pos = info["targets"], pos
        self.joints = [o["joint"] for o in info["objects"] if o.get("joint")]
        self.type = {b["tag"]: b.get("type", "") for b in info["modules"]}

    def _is(self, name, item):
        item = ALIAS.get(item, item); head = name.split("/")[0]; tag = head.split("_")[0]
        return head.endswith("_" + item) or self.type.get(tag) == item or (item == "bin" and "/bin" in name) or (item == "sink" and "/basin" in name)

    def place(self, ref):
        if ref in self.T:
            return ref
        item, _, site = ref.partition("/"); item, _, near = item.partition("@")
        c = [n for n in self.T if n.endswith("/" + site) and self._is(n, item)]
        if not c:
            raise LookupError(f"this lab has no '{ref}'")
        if near and near != "hood":                                                                  # the cabinet is only used when a task asks for it
            c = [n for n in c if not self._is(n, "hood")] or c
        if near:
            a = [self.pos(n) for n in self.T if self._is(n, near)]
            if not a:
                raise LookupError(f"this lab has no '{near}'")
            c.sort(key=lambda n: min(sum((x - y) ** 2 for x, y in zip(self.pos(n)[:2], q[:2])) for q in a))
        else:
            c.sort(key=lambda n: (abs(self.pos(n)[2] - 1.05) > .3, 0))                                # of stacked units, the one at working height
        return c[0]

    def part(self, ref):
        if ref in self.joints:
            return ref
        home = sorted((n for n in self.T if self._is(n, ref) and self.T[n].get("part")), key=lambda n: abs(self.pos(n)[2] - 1.05) > .3)
        home = home[0] if home else None
        if home is None:
            raise LookupError(f"this lab has no '{ref}' that opens")
        return next(j for j in self.joints if j.startswith(home.split("/")[0] + "/"))

    def task(self, t):
        """The same task with every name resolved."""
        fix = lambda s: {**s, **({"target": self.place(s["target"])} if "target" in s else {}), **({"part": self.part(s["part"])} if "part" in s else {}), **({"control": self.place(s["control"])} if "control" in s else {})}
        r = {**t, "objects": [{**o, "at": self.place(o["at"])} for o in t["objects"]], "skills": [fix(s) for s in t["skills"]], "start": {self.part(k): v for k, v in t.get("start", {}).items()}}
        used = set()
        for o in r["objects"]:
            if o["at"] in used:                                                                      # shared bench: take the next free spot of the same item
                o["at"] = next((n for n in self.T if n.rsplit("/", 1)[0] == o["at"].rsplit("/", 1)[0] and n not in used), None)
                if o["at"] is None:
                    raise LookupError("not enough free places for the objects in this lab")
            used.add(o["at"])
        return r
