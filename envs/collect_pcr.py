from ._base_task import Base_Task


class collect_pcr(Base_Task):
    """Open the thermocycler, put the finished PCR strip on ice, close the lid and return the reagent bottle to the fridge."""
    zh = "PCR 收样"

    def load_actors(self):
        self.add_object("strip", "strip", at="thermocycler/block")
        self.add_object("reagent", "bottle", at="workspace@thermocycler/spot0")

    def play_once(self):
        self.open_part("thermocycler")
        self.pick_place("strip", "ice_box/flat")
        self.close_part("thermocycler")
        self.open_part("fridge")
        self.pick_place("reagent", "fridge/shelf0")
        self.close_part("fridge")
