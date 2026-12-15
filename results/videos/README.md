# Robot video demonstrations

Run the automatic demo from the repository root:

```powershell
python "src/Leaky rate and Memory testing/experiments.py"
```

It trains one ESN per robot, then records four environment clips for Ant, four
for Swimmer, and one Ant clip that cycles through all four environments. No
keypad input is required. The MuJoCo viewer opens during each recording. Each
run writes a new timestamped folder here, split into `ant/` and `swimmer/`.

## Environments

- **Even:** stock flat floor; calm water for Swimmer.
- **Uneven:** Ant crosses physical raised tiles. Swimmer gets a reversing
  current and a visibly uneven bottom; the stock Swimmer model does not collide
  with that bottom.
- **Water:** Ant uses MuJoCo fluid drag. Swimmer uses increased fluid viscosity.
- **Sand:** Ant uses a sandy-colored, higher-friction floor. Swimmer uses a
  sandy bottom appearance and high-drag water as a sand-resistance proxy.

The Swimmer sand condition represents resistance in the water above a sandy
bottom, not a Swimmer moving over dry sand. These demo conditions are defined
in `src/Leaky rate and Memory testing/config.py` and built by `envs.py`.

The experiment runner changes scenes on a fixed schedule. Controller inputs
remain robot observations; environment names are used only to build the scene
and label the output manifest. The ESN keeps its reservoir state while the
Ant switching clip changes scenes.

## Automatic batch recorded 2026-12-15

The completed batch is in `automatic_batch_20261215T155024Z/`:

### Ant

- [Even](automatic_batch_20261215T155024Z/ant/ant_even_esn_seed42.mp4)
- [Uneven](automatic_batch_20261215T155024Z/ant/ant_uneven_esn_seed42.mp4)
- [Water](automatic_batch_20261215T155024Z/ant/ant_water_esn_seed42.mp4)
- [Sand](automatic_batch_20261215T155024Z/ant/ant_sand_esn_seed42.mp4)
- [Automatic environment cycle](automatic_batch_20261215T155024Z/ant/ant_esn_auto_switch_seed42.mp4)

### Swimmer

- [Even](automatic_batch_20261215T155024Z/swimmer/swimmer_even_esn_seed42.mp4)
- [Uneven current](automatic_batch_20261215T155024Z/swimmer/swimmer_uneven_esn_seed42.mp4)
- [Water](automatic_batch_20261215T155024Z/swimmer/swimmer_water_esn_seed42.mp4)
- [Sand resistance proxy](automatic_batch_20261215T155024Z/swimmer/swimmer_sand_esn_seed42.mp4)

## Existing baseline clips

These four earlier seed-42 clips are retained. Their filenames do not identify
which environment or leak/memory setting was recorded.

- [Ant CPG](ant/ant_cpg_seed42.mp4)
- [Ant reservoir/ESN](ant/ant_reservoir_seed42.mp4)
- [Swimmer CPG](swimmer/swimmer_cpg_seed42.mp4)
- [Swimmer reservoir/ESN](swimmer/swimmer_reservoir_seed42.mp4)
