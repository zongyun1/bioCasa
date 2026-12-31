from ._base_task import Base_Task


class freeze_samples(Base_Task):
    """Take the spun tube out of the centrifuge into the rack, then store the cryobox in the -80 freezer and close the door."""
    zh = "样品冻存"

    def load_actors(self):
        self.add_object("sample", "tube", at="centrifuge/slot0")
        self.add_object("box", "cryobox", at="workspace@freezer/spot0")
        self.set_open("centrifuge")

    def play_once(self):
        self.pick_place("sample", "falcon_rack@centrifuge/slot1")
        self.open_part("freezer")
        self.pick_place("box", "freezer/shelf1")
        self.close_part("freezer")
