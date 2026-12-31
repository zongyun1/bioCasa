from ._base_task import Base_Task


class unload_spin(Base_Task):
    """Open the centrifuge, put the spun sample on ice, return the balance tube to the rack and close the lid."""
    zh = "离心后取样"

    def load_actors(self):
        self.add_object("sample", "tube", at="centrifuge/slot0")
        self.add_object("balance_tube", "tube", at="centrifuge/slot2")

    def play_once(self):
        self.open_part("centrifuge")
        self.pick_place("sample", "ice_box/slot0")
        self.pick_place("balance_tube", "falcon_rack@centrifuge/slot0")
        self.close_part("centrifuge")
