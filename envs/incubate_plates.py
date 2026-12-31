from ._base_task import Base_Task


class incubate_plates(Base_Task):
    """Move the recovered culture from the shaker to the rack, then put the agar plates into the incubator and close the door."""
    zh = "平板培养"

    def load_actors(self):
        self.add_object("culture", "tube", at="shaker/slot0")
        self.add_object("plates", "dish", at="workspace@incubator/spot0")

    def play_once(self):
        self.pick_place("culture", "falcon_rack/slot0")
        self.open_part("incubator")
        self.pick_place("plates", "incubator/shelf0")
        self.close_part("incubator")
