from ._base_task import Base_Task


class passage_prep(Base_Task):
    """Bring the culture flask from the incubator and the medium from the fridge into the biosafety cabinet, closing both doors behind you."""
    zh = "细胞传代准备"

    def load_actors(self):
        self.add_object("cells", "tflask", at="incubator/shelf0")
        self.add_object("medium", "bottle", at="fridge/shelf0")

    def play_once(self):
        self.open_part("incubator")
        self.pick_place("cells", "workspace@hood/spot0")
        self.close_part("incubator")
        self.open_part("fridge")
        self.pick_place("medium", "workspace@hood/spot2")
        self.close_part("fridge")
