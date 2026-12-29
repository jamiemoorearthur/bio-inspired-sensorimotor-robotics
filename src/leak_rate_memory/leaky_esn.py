"""Leaky ESN policy aligned with Patanè et al. (2021, Front. Neurorobotics).

Key hyperparameters taken directly from Table 1 of that paper:
  - Reservoir neurons : 100
  - Leak (lambda)     : 0.3   (was 0.5 — smaller = more temporal memory)
  - Spectral radius   : 0.95  (was 0.9 — closer to edge of chaos for stability)
  - Input sparsity    : 20 %  (was dense — reduces input dependence)
  - Network sparsity  : 50 %  (was dense — standard RC practice)
  - Noise bias        : 0.001 (was absent — keeps neurons active during silence)
  - Readout function  : linear (was tanh — paper uses linear combination of states)
  - Washout           : 100 steps (was none — discards the initial transient)

The washout is exposed so evaluate_candidate() can skip the first N steps when
accumulating the training objective, matching the paper's training protocol.
"""
import numpy as np
from config import ESN_INPUT_SCALE, ESN_RESERVOIR_SIZE, ESN_SPECTRAL_RADIUS

# Paper-specified hyperparameters (Table 1, Patanè et al. 2021).
PAPER_LEAK_RATE      = 0.3
PAPER_SPECTRAL_RADIUS = 0.95
PAPER_INPUT_SPARSITY  = 0.20   # fraction of input→reservoir connections kept
PAPER_NET_SPARSITY    = 0.50   # fraction of reservoir→reservoir connections kept
PAPER_NOISE_BIAS      = 0.001  # added to hidden state each step
PAPER_WASHOUT         = 100    # discard this many initial steps from scoring


class LeakyESN:
    """Leaky ESN with paper-aligned hyperparameters.

    Fixed matrices: W_in (sparse, 20 %), W_res (sparse, 50 %, rho=0.95).
    Trained matrix: W_out (linear readout — no tanh on output).
    """

    def __init__(self, obs_dim, action_dim, leak_rate, memory_rate, seed,
                 reservoir_size=ESN_RESERVOIR_SIZE):
        rng = np.random.default_rng(seed)
        self.obs_dim     = obs_dim
        self.action_dim  = action_dim
        self.leak_rate   = leak_rate    # lambda in the paper's eq.
        self.memory_rate = memory_rate  # scales recurrent feedback
        self.noise_bias  = PAPER_NOISE_BIAS
        size             = reservoir_size

        # ── Input weights: 20 % sparse, uniform in [-input_scale, +input_scale] ──
        # 80 % of connections are set to zero before scaling.
        # This reduces over-reliance on any single input dimension.
        win_mask  = rng.random((size, obs_dim)) < PAPER_INPUT_SPARSITY
        win_raw   = rng.uniform(-ESN_INPUT_SCALE, ESN_INPUT_SCALE, (size, obs_dim))
        self.win  = (win_raw * win_mask).astype(np.float32)

        # ── Reservoir weights: 50 % sparse, scaled to spectral radius 0.95 ──
        # Spectral radius < 1 guarantees the Echo State Property (the network
        # forgets distant past inputs). 0.95 is at the edge of chaos where the
        # reservoir is most sensitive to its input history (Table 1).
        wres_mask = rng.random((size, size)) < PAPER_NET_SPARSITY
        wres_raw  = rng.normal(0, 1 / np.sqrt(size), (size, size))
        wres_raw  = wres_raw * wres_mask
        radius    = max(abs(np.linalg.eigvals(wres_raw)))
        if radius > 0:
            wres_raw = wres_raw * (PAPER_SPECTRAL_RADIUS / radius)
        self.w    = wres_raw.astype(np.float32)

        # ── Readout: linear (no tanh), initialised to zero ──
        # The paper uses a linear readout map y(n) = W_out @ x(n).
        # Removing tanh from the output means the action range is unbounded
        # before clipping — clipping at the actuator limits then provides the
        # nonlinearity that keeps motor commands safe.
        self.readout = np.zeros((action_dim, size), dtype=np.float32)
        self.state   = np.zeros(size, dtype=np.float32)

    def act(self, observation):
        x = np.asarray(observation, dtype=np.float32).reshape(-1)
        if x.size != self.obs_dim:
            raise ValueError("Observation size changed")

        # ── Reservoir update (eq. from Patanè et al. 2021) ──
        # candidate = tanh( W_in @ u(n)  +  memory_rate * W_res @ x(n-1) )
        # The noise bias keeps neurons from saturating to zero during silence.
        candidate  = np.tanh(
            self.win @ x
            + self.memory_rate * (self.w @ self.state)
            + self.noise_bias
        )
        # x(n) = (1 - lambda) * x(n-1)  +  lambda * candidate
        self.state = (
            (1 - self.leak_rate) * self.state + self.leak_rate * candidate
        ).astype(np.float32)

        # ── Linear readout: y(n) = W_out @ x(n) ──
        # No tanh here — matches the paper's linear combination readout.
        return self.readout @ self.state

    def reset(self):
        self.state.fill(0)

    def get_parameters(self):
        return self.readout.ravel().copy()

    def set_parameters(self, parameters):
        self.readout[:] = np.asarray(parameters).reshape(self.readout.shape)
