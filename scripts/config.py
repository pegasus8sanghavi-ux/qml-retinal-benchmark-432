# aa file ma 432 quantum config ni grid banaveli che
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
# aa class Config data ane model nu structure sambhale che
class Config:
    n_qubits: int                                                          
    depth: int                                      
    encoding: str                                           
    entanglement: str                          
    readout: str = "pz"                                                       
    seed: int = 42

    @property
    # aa function tag niche mujab nu kam ane calculation kare che
    def tag(self) -> str:
        return (f"N{self.n_qubits}_L{self.depth}_{self.encoding}"
                f"_{self.entanglement}_{self.readout}")


GRID = {
    "n_qubits": [4, 6, 8],
    "depth": [1, 3, 5],
    "encoding": ["basis", "angle", "amplitude", "iqp"],
    "entanglement": ["none", "ring", "full"],
    "readout": ["pz", "probs"],
}

NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]                                           
NOISE_TYPES = ["depolarizing", "bitflip", "phaseflip"]
