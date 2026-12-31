# Changelog

## Unreleased

- Remove Twin, the approximate engine: `SimulationBackend::Twin`, its options,
  error codes, headers, tests and tools. Its last version is on the branch and
  tag `twin-final`. The exact engines and the numbers of what stays are
  unchanged.
- Conditions and targets: the pitch goes on to 180 degrees past vertical, where
  the yaw and the roll used to flip, and the checkpoint count holds every pass
  of the lap line and the finish as well.
- Read more of the game's own replays: those marked `E` (United's stunt medals),
  those of game 2.11.4 (United's race medals) and TMr.6 replays with several
  ghosts, whose inputs can now be read. A replay that holds no inputs says so
  instead of "could not be decoded".
- CUDA and HIP searches end an attempt with its finish for every target, as the
  CPU does: velocity, point, pose, distance, volume and gate targets went on
  scoring the car after it, when their window reached that far.
- CUDA and HIP searches find a checkpoint or distance target's checkpoint by its
  map slot in a tick that takes several, however many, and rank a finish at the
  best's very time with fewer inputs first.

## 0.2.5

- Fix CUDA/HIP segmented search returning out-of-order inputs after a winner
  is promoted or when the baseline has inputs just beyond the search horizon.
  Keep boundary restoration inputs visible to mutation; CPU behavior and GPU
  kernels are unchanged.

## 0.2.4

- Add CUDA/HIP candidate mutation restricted to randomly selected segments,
  preserving baseline controls outside the selected segments and allowing
  the changed-segment count to be updated between batches.
- Add custom polygon-prism volume entry evaluation on CUDA and generated HIP.
- Retain checkpoint-time evaluation on CUDA and HIP; CPU behavior is unchanged.
