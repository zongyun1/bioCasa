from ._base_task import Base_Task


class store_medium(Base_Task):
    """Turn off the hotplate, take the beaker off to the bench, and store the medium bottle in the fridge."""
    zh = "培养基收尾入库"

    def load_actors(self):
        self.add_object("beaker", "beaker", at="hotplate/plate")
        self.add_object("medium", "bottle", at="workspace@balance/spot1")

    def play_once(self):
        self.turn("hotplate/knob")
        self.pick_place("beaker", "workspace@balance/spot0")
        self.open_part("fridge")
        self.pick_place("medium", "fridge/shelf0")
        self.close_part("fridge")
