from ._base_task import Base_Task


class heat_shock(Base_Task):
    """Heat-shock the competent cells: from ice into the heat block, back on ice, then into the shaker for recovery."""
    zh = "热激转化"

    def load_actors(self):
        self.add_object("cells", "tube", at="ice_box/slot0")

    def play_once(self):
        self.pick_place("cells", "heat_block/slot0")
        self.pick_place("cells", "ice_box/slot0")
        self.pick_place("cells", "shaker/slot0")
