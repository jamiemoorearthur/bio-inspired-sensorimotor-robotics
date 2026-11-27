"""Run the saved Hopf-trained ESN readout in a native MuJoCo viewer.

Examples:
    python -m src.simulations.run_hopf_esn_viewer --env Ant-v5 --surface even
    python -m src.simulations.run_hopf_esn_viewer --env Ant-v5 --surface uneven
    python -m src.simulations.run_hopf_esn_viewer --env Swimmer-v5 --surface water

The network learned to predict the next Hopf oscillator position from the
current four oscillator positions. Those predictions drive the actuators,
with no robot observations fed into the reservoir. This is an open-loop
Hopf-to-ESN imitation demo, not a robot-trained adaptive policy.
"""

from __future__ import annotations

import argparse
import tkinter as tk
import tempfile
import time
from pathlib import Path
from tkinter import ttk

import gymnasium as gym
import mujoco.viewer
import numpy as np

from src.models.esn_model_reservoir_computing import (
    HOPF_ALPHA,
    HOPF_DT,
    HOPF_FREQUENCY_HZ,
    HOPF_MU,
    rk4_hopf_step,
)
from src.simulations.benchmark_controller_surfaces import (
    SURFACES,
    write_surface_xml,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_FILE = REPO_ROOT / "results" / "models" / "esn_hopf_best_weights.npz"
TUNED_WEIGHTS_FILE = REPO_ROOT / "results" / "models" / "esn_hopf_slider_tuned_weights.npz"
PHASE_OFFSETS = np.array([0.0, np.pi, np.pi, 0.0])  # FL, FR, HL, HR.
LEG_NAMES = ("FL", "FR", "HL", "HR")


class HopfDrivenESN:
    """Load trained reservoir/readout weights and advance Hopf inputs live."""

    def __init__(self, weights_path: Path):
        """Load the best sweep model and initialize its recurrent state."""
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Trained weights missing at {weights_path}. Run "
                "python -m src.models.esn_model_reservoir_computing first."
            )
        with np.load(weights_path) as saved:
            self.rho = float(saved["rho"])
            self.input_weights = saved["input_weights"].copy()
            self.reservoir_weights = saved["reservoir_weights"].copy()
            self.readout_weights = saved["readout_weights"].copy()
            self.readout_intercept = saved["readout_intercept"].copy()
            self.ridge_alpha = float(saved["ridge_alpha"])
        self.leak_rate = 0.3  # Must match LEAK_RATE used to train the model.
        expected = (64, 4)
        if self.input_weights.shape != expected:
            raise ValueError(
                f"Expected saved ESN input weights shaped {expected}; "
                f"found {self.input_weights.shape}. Regenerate Hopf weights."
            )
        self.reset()
        self.original_readout_weights = self.readout_weights.copy()
        self.original_readout_intercept = self.readout_intercept.copy()

    def reset(self) -> None:
        """Clear the reservoir and restart the four Hopf oscillators."""
        radius = np.sqrt(HOPF_MU)
        self.hopf_state = np.stack(
            (radius * np.cos(PHASE_OFFSETS), radius * np.sin(PHASE_OFFSETS))
        )
        self.reservoir_state = np.zeros(self.reservoir_weights.shape[0])
        self.latest_action = np.zeros(4)

    def advance(self, control_dt: float) -> np.ndarray:
        """Integrate Hopf states at training dt and produce the next-step ESN output."""
        elapsed = 0.0
        omega = 2.0 * np.pi * HOPF_FREQUENCY_HZ
        # Preserve the ESN's 100 Hz training cadence while matching robot control dt.
        while elapsed < control_dt - 1e-12:
            dt = min(HOPF_DT, control_dt - elapsed)
            self.hopf_state = rk4_hopf_step(
                self.hopf_state, dt, HOPF_ALPHA, HOPF_MU, omega
            )
            hopf_position = self.hopf_state[0] / np.sqrt(HOPF_MU)
            candidate = np.tanh(
                self.input_weights @ hopf_position
                + self.reservoir_weights @ self.reservoir_state
            )
            self.reservoir_state = (
                (1.0 - self.leak_rate) * self.reservoir_state
                + self.leak_rate * candidate
            )
            self.latest_action = np.clip(
                self.readout_weights @ self.reservoir_state
                + self.readout_intercept,
                -1.0,
                1.0,
            )
            elapsed += dt
        return self.latest_action.copy()

    def save(self, output_path: Path) -> None:
        """Save the currently tuned readout with the original reservoir matrices."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_path,
            rho=self.rho,
            input_weights=self.input_weights,
            reservoir_weights=self.reservoir_weights,
            readout_weights=self.readout_weights,
            readout_intercept=self.readout_intercept,
            ridge_alpha=self.ridge_alpha,
        )


class ReadoutSliderPanel:
    """Small, low-refresh Tk panel for live ESN readout weight/bias edits."""

    def __init__(self, policy: HopfDrivenESN):
        """Create selectors and sliders that edit the active ESN readout arrays."""
        self.policy = policy
        self.is_open = True
        self.root = tk.Tk()
        self.root.title("Hopf ESN readout sliders — MuJoCo run")
        self.root.geometry("480x330")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        tk.Label(
            self.root,
            text="Edits apply to the next MuJoCo control step.",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=(10, 4))
        tk.Label(
            self.root,
            text="Choose one output leg and reservoir unit, then tune its readout weight and bias.",
            wraplength=440,
        ).pack(pady=(0, 10))

        selector_row = tk.Frame(self.root)
        selector_row.pack(fill="x", padx=18)
        tk.Label(selector_row, text="Output leg").grid(row=0, column=0, sticky="w")
        self.output_var = tk.StringVar(value=LEG_NAMES[0])
        output_menu = ttk.Combobox(
            selector_row, textvariable=self.output_var, values=LEG_NAMES,
            state="readonly", width=8,
        )
        output_menu.grid(row=0, column=1, padx=(8, 24), sticky="w")
        output_menu.bind("<<ComboboxSelected>>", self._selection_changed)
        tk.Label(selector_row, text="Reservoir unit").grid(row=0, column=2, sticky="w")
        self.unit_var = tk.IntVar(value=0)
        self.unit_scale = tk.Scale(
            selector_row, from_=0, to=policy.reservoir_weights.shape[0] - 1,
            orient="horizontal", showvalue=True, resolution=1, length=130,
            variable=self.unit_var, command=self._selection_changed,
        )
        self.unit_scale.grid(row=0, column=3, sticky="w")

        self.weight_var = tk.DoubleVar(value=0.0)
        tk.Label(self.root, text="Selected readout weight").pack(anchor="w", padx=18)
        self.weight_scale = tk.Scale(
            self.root, from_=-2.5, to=2.5, resolution=0.01,
            orient="horizontal", length=430, variable=self.weight_var,
            command=self._weight_changed,
        )
        self.weight_scale.pack(padx=18)

        self.bias_var = tk.DoubleVar(value=0.0)
        tk.Label(self.root, text="Selected output bias").pack(anchor="w", padx=18)
        self.bias_scale = tk.Scale(
            self.root, from_=-2.5, to=2.5, resolution=0.01,
            orient="horizontal", length=430, variable=self.bias_var,
            command=self._bias_changed,
        )
        self.bias_scale.pack(padx=18)

        buttons = tk.Frame(self.root)
        buttons.pack(pady=10)
        tk.Button(buttons, text="Reset trained readout", command=self.reset).pack(
            side="left", padx=6
        )
        tk.Button(buttons, text="Save tuned weights", command=self.save).pack(
            side="left", padx=6
        )
        self.status = tk.StringVar(value="Using the saved trained weights.")
        tk.Label(self.root, textvariable=self.status, wraplength=440).pack(pady=(0, 8))
        self._refresh_controls()

    def _indices(self) -> tuple[int, int]:
        """Return the currently selected action output and reservoir unit."""
        return LEG_NAMES.index(self.output_var.get()), int(self.unit_var.get())

    def _refresh_controls(self) -> None:
        """Display the current selected weight and bias without changing them."""
        output, unit = self._indices()
        self.weight_var.set(float(self.policy.readout_weights[output, unit]))
        self.bias_var.set(float(self.policy.readout_intercept[output]))

    def _selection_changed(self, _value=None) -> None:
        """Switch the controls to the newly selected output/unit pair."""
        self._refresh_controls()

    def _weight_changed(self, value: str) -> None:
        """Apply the slider's coefficient to the selected readout connection."""
        output, unit = self._indices()
        self.policy.readout_weights[output, unit] = float(value)
        self.status.set(f"Changed {LEG_NAMES[output]} readout weight from reservoir unit {unit}.")

    def _bias_changed(self, value: str) -> None:
        """Apply the slider's offset to the selected action output."""
        output, _unit = self._indices()
        self.policy.readout_intercept[output] = float(value)
        self.status.set(f"Changed {LEG_NAMES[output]} action bias.")

    def reset(self) -> None:
        """Restore all readout coefficients and biases from the trained file."""
        self.policy.readout_weights[:] = self.policy.original_readout_weights
        self.policy.readout_intercept[:] = self.policy.original_readout_intercept
        self._refresh_controls()
        self.status.set("Restored the trained readout weights and biases.")

    def save(self) -> None:
        """Save current edited values to a separate NPZ file."""
        self.policy.save(TUNED_WEIGHTS_FILE)
        self.status.set(f"Saved tuned weights to {TUNED_WEIGHTS_FILE.name}.")

    def update(self) -> None:
        """Process pending slider/window events without running an animation loop."""
        if self.is_open:
            self.root.update_idletasks()
            self.root.update()

    def close(self) -> None:
        """Close the control panel and signal the simulation loop to stop."""
        self.is_open = False
        self.root.destroy()


def robot_action(env_name: str, oscillator_output: np.ndarray, action_space) -> np.ndarray:
    """Map the four learned Hopf predictions to the selected robot's actuators."""
    if env_name == "Ant-v5":
        fl, fr, hl, hr = np.clip(oscillator_output, -1.0, 1.0)
        # Gymnasium Ant motor order is HR, FL, FR, HL, with opposing hip/ankle signs.
        action = np.asarray((hr, -hr, fl, -fl, fr, -fr, hl, -hl), dtype=np.float32)
    else:
        # Swimmer has two segment motors; use the first two learned oscillator outputs.
        action = np.asarray(oscillator_output[:2], dtype=np.float32)
    return np.clip(action, action_space.low, action_space.high).reshape(action_space.shape)


def main(argv: list[str] | None = None) -> None:
    """Launch a visible MuJoCo simulation and drive it with saved Hopf ESN weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("Ant-v5", "Swimmer-v5"), default="Ant-v5")
    parser.add_argument("--surface", choices=SURFACES, default="even")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=0, help="0 runs until the viewer closes.")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_FILE)
    args = parser.parse_args(argv)
    if args.steps < 0:
        parser.error("--steps must be zero or greater.")

    policy = HopfDrivenESN(args.weights)
    controls = ReadoutSliderPanel(policy)
    with tempfile.TemporaryDirectory(prefix="hopf_esn_viewer_") as temp:
        xml_path = write_surface_xml(args.env, args.surface, Path(temp))
        env = gym.make(args.env, **({"xml_file": str(xml_path)} if xml_path else {}))
        viewer = None
        try:
            observation, _ = env.reset(seed=args.seed)
            del observation  # The Hopf-trained demonstration is intentionally open-loop.
            control_dt = float(env.unwrapped.dt)
            viewer = mujoco.viewer.launch_passive(
                env.unwrapped.model,
                env.unwrapped.data,
            )
            print(f"Environment: {args.env}; profile: {args.surface}")
            print(f"Control interval: {control_dt:.3f} s; trained reservoir rho: {policy.rho:.2f}")
            print("Live view uses Hopf oscillator states -> trained ESN -> robot actuators.")
            print("Robot sensor observations are not inputs to this trained model.")
            print("Use the small ESN slider window to edit a readout weight or output bias live.")

            total_reward = 0.0
            episode_steps = 0
            total_steps = 0
            next_tick = time.perf_counter()
            while (
                viewer.is_running()
                and controls.is_open
                and (args.steps == 0 or total_steps < args.steps)
            ):
                controls.update()
                oscillator_action = policy.advance(control_dt)
                action = robot_action(args.env, oscillator_action, env.action_space)
                _obs, reward, terminated, truncated, _info = env.step(action)
                total_reward += float(reward)
                episode_steps += 1
                total_steps += 1
                viewer.sync()

                if total_steps % 100 == 0:
                    print(
                        f"step={total_steps:5d} episode_step={episode_steps:4d} "
                        f"reward={total_reward:8.2f} "
                        f"ESN action={np.array2string(oscillator_action, precision=2)}"
                    )
                if terminated or truncated:
                    print(
                        f"Episode ended after {episode_steps} steps; "
                        f"episode reward={total_reward:.2f}; resetting."
                    )
                    _obs, _info = env.reset()
                    policy.reset()
                    total_reward = 0.0
                    episode_steps = 0

                # Pace the simulation at real time; this avoids a busy CPU loop.
                next_tick += control_dt
                delay = next_tick - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_tick = time.perf_counter()
        finally:
            if viewer is not None:
                viewer.close()
            env.close()
            if controls.is_open:
                controls.close()


if __name__ == "__main__":
    main()
