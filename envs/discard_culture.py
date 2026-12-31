from ._base_task import Base_Task


class discard_culture(Base_Task):
    """Take the contaminated culture flask out of the incubator into the biohazard bin, close the incubator and throw away the used plates."""
    zh = "废弃培养物处理"

    def load_actors(self):
        self.add_object("cells", "tflask", at="incubator/shelf0")
        self.add_object("dish", "dish", at="workspace@bin/spot0")

    def play_once(self):
        self.open_part("incubator")
        self.pick_place("cells", "bin/bin0")
        self.close_part("incubator")
        self.pick_place("dish", "bin/bin1")
