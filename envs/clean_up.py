from ._base_task import Base_Task


class clean_up(Base_Task):
    """Drop the used petri dish into the biohazard bin, put the beaker in the sink, return the reagent to the fridge and close it."""
    zh = "实验后清理"

    def load_actors(self):
        self.add_object("dish", "dish", at="workspace@bin/spot0")
        self.add_object("beaker", "beaker", at="workspace@balance/spot0")
        self.add_object("reagent", "bottle", at="workspace@balance/spot2")

    def play_once(self):
        self.pick_place("dish", "bin/bin0")
        self.pick_place("beaker", "sink/basin")
        self.open_part("fridge")
        self.pick_place("reagent", "fridge/shelf0")
        self.close_part("fridge")
