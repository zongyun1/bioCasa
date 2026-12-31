from ._base_task import Base_Task


class check_cells(Base_Task):
    """Take the culture flask from the incubator to the imager, then return it and close the door."""
    zh = "细胞观察"

    def load_actors(self):
        self.add_object("cells", "tflask", at="incubator/shelf0")

    def play_once(self):
        self.open_part("incubator")
        self.pick_place("cells", "imager/stage")
        self.pick_place("cells", "incubator/shelf0")
        self.close_part("incubator")
