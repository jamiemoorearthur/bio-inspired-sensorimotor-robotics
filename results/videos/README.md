# Leaky rate and memory videos

Videos are grouped by robot. The links below point to the MP4 files currently
present in this folder.

## Ant

- [CPG controller, seed 42](ant/ant_cpg_seed42.mp4)
- [Reservoir/ESN controller, seed 42](ant/ant_reservoir_seed42.mp4)

Ant conditions defined in `src/Leaky rate and Memory testing/config.py` are:

- **Flat:** the stock level floor.
- **Slope:** the floor is rotated by the configured slope level (`0.15`).
- **Rough:** floor friction is multiplied by `1.3` (roughness level `0.3`).
- **Keypad 4:** repeats the flat baseline.

## Swimmer

- [CPG controller, seed 42](swimmer/swimmer_cpg_seed42.mp4)
- [Reservoir/ESN controller, seed 42](swimmer/swimmer_reservoir_seed42.mp4)

Swimmer conditions defined in `src/Leaky rate and Memory testing/config.py`
change the fluid viscosity multiplier:

- **Low:** `1.0` times the stock viscosity.
- **Medium:** `1.5` times the stock viscosity.
- **High:** `2.0` times the stock viscosity.
- **Keypad 4:** repeats the low-viscosity baseline.

The intended comparison is rhythmic actions from the CPG oscillator policy
against actions from the observation-driven ESN reservoir. Terrain and
viscosity settings describe the simulated environment; they are not controller
inputs. The existing filenames do not identify the condition or the ESN leak
and memory settings used for each recording.

## Availability

There are four MP4 files in the video folder at the time this index was
written. The existing filenames identify robot, controller, and seed, but no
per-video condition manifest was found, so these clips cannot be assigned to
the slope, rough, medium, or high conditions from their filenames alone.
Condition-specific recordings and the Ant ESN environment-switching clip
should be added here when those MP4s exist.
