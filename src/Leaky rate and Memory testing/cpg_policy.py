"""Trainable oscillator policy baseline; observations are intentionally ignored."""
import numpy as np
from config import CPG_AMPLITUDE, CPG_DT, CPG_FREQUENCY


class CPGPolicy:
    def __init__(self, action_dim, seed):
        self.action_dim = action_dim
        self.phase = 0.0
        self.parameters = np.zeros(action_dim * 2, dtype=np.float32)
        self.parameters[:action_dim] = np.log(
            CPG_AMPLITUDE / (1 - CPG_AMPLITUDE)
        )

    def reset(self):
        self.phase = 0.0

    def act(self, observation):
        amplitude = 1 / (1 + np.exp(-self.parameters[:self.action_dim]))
        offsets = self.parameters[self.action_dim:]
        action = amplitude * np.sin(self.phase + offsets)
        self.phase += CPG_DT * CPG_FREQUENCY
        return action

    def get_parameters(self):
        return self.parameters.copy()

    def set_parameters(self, parameters):
        self.parameters[:] = parameters
