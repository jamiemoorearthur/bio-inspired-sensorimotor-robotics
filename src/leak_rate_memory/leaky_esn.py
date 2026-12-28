"""Sensor-only leaky ESN policy with fixed reservoir and trainable readout."""
import numpy as np
from config import ESN_INPUT_SCALE, ESN_RESERVOIR_SIZE, ESN_SPECTRAL_RADIUS


class LeakyESN:
    def __init__(self, obs_dim, action_dim, leak_rate, memory_rate, seed,
                 reservoir_size=ESN_RESERVOIR_SIZE):
        rng = np.random.default_rng(seed)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.leak_rate = leak_rate
        self.memory_rate = memory_rate
        size = reservoir_size
        self.win = rng.uniform(-ESN_INPUT_SCALE, ESN_INPUT_SCALE,
                               (size, obs_dim)).astype(np.float32)
        w = rng.normal(0, 1 / np.sqrt(size), (size, size))
        radius = max(abs(np.linalg.eigvals(w)))
        self.w = (w * (ESN_SPECTRAL_RADIUS / radius)).astype(np.float32)
        self.readout = np.zeros((action_dim, size), dtype=np.float32)
        self.state = np.zeros(size, dtype=np.float32)

    def act(self, observation):
        x = np.asarray(observation, dtype=np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError("Observation size changed")
        candidate = np.tanh(self.win @ x +
                            self.memory_rate * (self.w @ self.state))
        self.state = ((1 - self.leak_rate) * self.state +
                      self.leak_rate * candidate).astype(np.float32)
        return np.tanh(self.readout @ self.state)

    def reset(self):
        self.state.fill(0)

    def get_parameters(self):
        return self.readout.ravel().copy()

    def set_parameters(self, parameters):
        self.readout[:] = np.asarray(parameters).reshape(self.readout.shape)
