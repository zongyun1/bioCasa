from ._base_task import Base_Task


class make_medium(Base_Task):
    """Weigh the beaker on the balance, move it to the hotplate and turn the heating knob."""
    zh = "配培养基"

    def load_actors(self):
        self.add_object("beaker", "beaker", at="workspace@balance/spot0")

    def play_once(self):
        self.pick_place("beaker", "balance/pan")
        self.pick_place("beaker", "hotplate/plate")
        self.turn("hotplate/knob")
