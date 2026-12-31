from ._base_task import Base_Task


class pellet_culture(Base_Task):
    """Move the overnight culture from the shaker into the centrifuge, load the balance tube opposite, close the lid and start the spin."""
    zh = "质粒小提：离心收菌"

    def load_actors(self):
        self.add_object("culture", "tube", at="shaker/slot0")
        self.add_object("balance_tube", "tube", at="falcon_rack@centrifuge/slot0")
        self.set_open("centrifuge")

    def play_once(self):
        self.pick_place("culture", "centrifuge/slot0")
        self.pick_place("balance_tube", "centrifuge/slot2")
        self.close_part("centrifuge")
        self.press("centrifuge/start")
