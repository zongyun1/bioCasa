from ._base_task import Base_Task


class pcr_setup(Base_Task):
    """Take the reagent bottle out of the fridge to the bench, close the fridge, load the PCR strip from the ice box into the thermocycler, close the lid and start the run."""
    zh = "PCR 上机"

    def load_actors(self):
        self.add_object("reagent", "bottle", at="fridge/shelf0")
        self.add_object("strip", "strip", at="ice_box/flat")
        self.set_open("thermocycler", 1.17)

    def play_once(self):
        self.open_part("fridge")
        self.pick_place("reagent", "workspace@thermocycler/spot0")
        self.close_part("fridge")
        self.pick_place("strip", "thermocycler/block")
        self.close_part("thermocycler")
        self.press("thermocycler/start")
