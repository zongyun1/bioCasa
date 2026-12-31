from ._base_task import Base_Task


class digest_dna(Base_Task):
    """Bring the buffer from the fridge to the bench, close the fridge, incubate the DNA tube in the heat block, then keep it on ice."""
    zh = "酶切反应"

    def load_actors(self):
        self.add_object("buffer", "bottle", at="fridge/shelf0")
        self.add_object("dna", "tube", at="ice_box/slot0")

    def play_once(self):
        self.open_part("fridge")
        self.pick_place("buffer", "workspace@heat_block/spot0")
        self.close_part("fridge")
        self.pick_place("dna", "heat_block/slot0")
        self.pick_place("dna", "ice_box/slot0")
