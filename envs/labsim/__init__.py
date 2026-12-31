"""What a laboratory adds to rigid bodies: temperature, contamination by touch, instruments with states, liquid in open vessels.

All parts only READ the simulator state. The physics, the demonstrations and the success check stay the same, so saved episodes can be scored afterwards.
  env = make_env("thaw_cells", "galley", labsim=True)       env.step(a) then also advances env.labsim; env.labsim.report() gives the numbers
Coefficients are nominal values from textbook formulas and are not calibrated against real equipment."""
from .lab import LabSim                                                          # noqa: F401
