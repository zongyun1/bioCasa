from ._base_task import Base_Task


class thaw_cells(Base_Task):
    """Take the cryobox out of the -80 freezer to the bench, close the freezer, then warm the cell tube from the ice box in the heat block."""
    zh = "冻存细胞复苏"

    def load_actors(self):
        self.add_object("box", "cryobox", at="freezer/shelf1")
        self.add_object("cells", "tube", at="ice_box/slot0")

    def play_once(self):
        self.open_part("freezer")
        self.pick_place("box", "workspace@freezer/spot0")
        self.close_part("freezer")
        self.pick_place("cells", "heat_block/slot0")
