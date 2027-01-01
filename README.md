# ForeverValidator: TrackMania United Forever physics engine and replay validator

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/hero-dark.svg">
  <img src=".github/readme/hero-light.svg" alt="ForeverValidator: the TrackMania United Forever physics engine. A C15-Speed run stepped tick by tick with AdvanceTicks, drawn over the map's contours" width="100%">
</picture>

[![Release](https://img.shields.io/github/v/release/Skycrafter-dev/ForeverValidator?style=flat-square&color=141a22)](https://github.com/Skycrafter-dev/ForeverValidator/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-141a22?style=flat-square)](LICENSE)
[![Website](https://img.shields.io/badge/website-forevervalidator-141a22?style=flat-square)](https://skycrafter-dev.github.io/ForeverValidator/)

ForeverValidator is the physics of TrackMania United Forever (TMUF) as a
C++17 engine. Load any map from your own game install, drive it with inputs,
step it one 10 ms tick at a time and read the car's exact state, the same as the game
down to the last bit. All seven environments, every car, every game mode. Save
and rewind the whole simulation, change the inputs, or run thousands of copies
at once on the GPU.
Replay validation, the command-line tool, is built on top of it: it checks
that a `.Replay.Gbx` file's inputs really drive the car to the recorded finish
time. [ForeverTAS](https://github.com/Skycrafter-dev/ForeverTAS), a TAS tool for
TrackMania Forever, runs its searches on ForeverValidator.

## Run the simulation

```cpp
#include <forevervalidator/experimental/physics_sandbox.h>
#include <forevervalidator/native.h>

#include <utility>

using namespace forevervalidator;
using namespace forevervalidator::experimental;

int main() {
    auto packs = OpenInstalledPackDirectory("/path/to/TmUnitedForever/Packs");
    auto sandbox = CreatePhysicsSandbox(std::move(packs).Value(), {});
    auto replay = ReadNativeReplayFile("run.Replay.Gbx", {"run.Replay.Gbx"});

    auto &sim = sandbox.Value();
    auto state = sim.LoadReplay(
            {replay.Value().data(), replay.Value().size()}, {"run.Replay.Gbx"});
    auto start = sim.CaptureState();                // save the whole simulation

    while (!state.Value().raceCompleted) {
        state = sim.AdvanceTicks(1);                // one tick = 10 ms
        const auto &car = state.Value().car;        // position, rotation, speed, wheels...
    }

    state = sim.RestoreState(start.Value());        // rewind to the start
}
```

That loop is what drew the path in the picture above. Error checks are left
out; every call returns a `Result` you can test.

What else a `PhysicsSandbox` does:

- `ReplaceInputs` swaps the whole input timeline; `ReplaceInputWindow` only a
  time range.
- `LoadScenario` starts from a bare `.Challenge.Gbx` map instead of a replay
  (with `PhysicsSandboxTimelineMode::Canonical` and a time horizon).
- `ReadScene` gives you the map's collision triangles and the car's collision
  shapes; `ReadRenderScene` its meshes and materials.
- `ClonePhysicsSandbox` and `AdvancePhysicsSandboxes` run many simulations side
  by side; `CreatePhysicsSandboxCudaSearchSession` runs whole batches of input
  variations on an NVIDIA GPU (any environment) and returns the best.

The header is `<forevervalidator/experimental/physics_sandbox.h>`; the API can
still change. Snapshots don't copy the map's static collision data, so saving
and restoring is cheap.

## Speed

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/speed-dark.svg">
  <img src=".github/readme/speed-light.svg" alt="Ticks simulated per second: reference 34k and optimized CPU 864k on one core, 4.9M on 6 cores and 6.1M with 12 threads; GPU searches 88M to 217M on an RTX 5060, 93M to 211M on an RX 9070 XT" width="100%">
</picture>

All backends give identical results. CPU numbers are the median over 10
Stadium campaign replays on a Ryzen 5 9600X.

On a normal Stadium map, a search tries 467k candidate runs per second on an
RTX 5060 (`cuda`) and 484k on an RX 9070 XT (`hip`). On a light stunt map both
pass 1.1 million. Each candidate covers 3 seconds of a run, 131,072 are tried
at once, and the numbers are medians once the search has warmed up.

## Validate a replay

1. Download `forevervalidator` for Linux or Windows from the
   [latest release](https://github.com/Skycrafter-dev/ForeverValidator/releases/latest).
2. Point it at the `Packs` folder of your TrackMania United Forever install
   and a replay:

```sh
forevervalidator --pak-dir "/path/to/TmUnitedForever/Packs" run.Replay.Gbx
```

The JSON report goes to standard output; exit status 0 means valid.

### Game files

You need the `Packs` directory of a complete **United** Forever install
(`packlist.dat` plus the Alpine, Speed, Rally, Island, Coast, Bay, Stadium,
Game and Resource packs). Nations Forever isn't enough: it only has Stadium.
Nations Forever (TMNF) replays are Stadium replays and validate the same way
with United game files.
No game files are included in this repository.

Some TMUnlimiter maps need two more folders of the player's own TrackMania
documents folder (`Documents/TmForever`). They are found by themselves when
they are in the usual place, or can be given:

- `--blocks-dir`: the `Blocks` folder, with the blocks players made. A replay
  only names them. Blocks that are not found are listed in the report as
  `missing_blocks`.
- `--tracks-dir`: the `Tracks` folder. TMUnlimiter 0.6 and 0.7 keep some block
  changes only in the map's own file, so such a replay can only be followed
  with that map in the folder.

## Supported content

| Environment | Snow | Desert | Rally | Island | Coast | Bay | Stadium |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Car | SnowCar | DesertCar | RallyCar | IslandCar | CoastCar | BayCar | StadiumCar |

Any car on any environment (all 49 combinations), picked from the replay
itself. Race, Platform, Puzzle and Stunts modes, including shortcut and
multilap maps. Stunt scores are simulated, not copied from the replay.
Custom cars and custom physics are not supported.

Replays driven with the mod TMUnlimiter and maps made with it are recognised:
their blocks are placed as the mod places them, and the clips and triggers that
change the car run on every backend but Vulkan. Block types made by players are
read from the `Blocks` folder of the player's TrackMania documents. The report
names what a map has that is not simulated (`tmunlimiter_not_simulated`) and the
blocks that were not found (`missing_blocks`). Textures that players drew for
them only matter to a viewer: the sandbox names those that the folder
`Blocks/Textures` does not have.

Replays made with scripted inputs (TAS) are detected from their input clock.
They are still checked against their ghost, but reported as
`scripted_replay` and never as valid for competition.

The CUDA and HIP backends run every environment and car in all four modes, like
the CPU backends. Vulkan covers Stadium/StadiumCar.

## Command line

Validate a whole folder in a batch and write one JSON file per replay:

```sh
forevervalidator --pak-dir "/path/to/Packs" --out-dir results/ replays/
```

| Option | What it does |
| --- | --- |
| `--out FILE` | write a single report to a file |
| `--out-dir DIR` | write one report per replay |
| `--backend NAME` | `reference` (default for one replay), `optimized-cpu`, `speculative-ticking`, `batched` (default for several), `cuda` |
| `--batch-size N` | replays loaded and submitted together (default 10) |
| `--requested-samples N` | compare only N evenly spread ghost samples; the whole run is still simulated |

Exit status: 0 valid, 1 invalid, another nonzero code when the replay can't
be decoded, the assets can't be loaded or the simulation can't run.

The verdict in the JSON report (`forevervalidator-result-v2`):

| Field | |
| --- | --- |
| `status` | `valid`, `invalid`, or `unavailable` when there is nothing to compare |
| `caveats` | what a valid replay needs that the game's own validation does not have. Empty: the game accepts the replay as well |
| `reason` | `null` for a valid replay, else its `kind`: `wrong_simulation`, `race_time_mismatch`, `respawn_count_mismatch`, `stunts_score_mismatch`, `scripted_replay`, `incompatible_replay_version`, ... |

```json
"status":"valid","caveats":[{"kind":"countdown_length","recorded_ms":2540,"stock_ms":2600},{"kind":"map_world","world":"tmunlimiter","version":"1.3"}],"reason":null
```

| `kind` of a caveat | The replay repeats with |
| --- | --- |
| `countdown_length` | a countdown of `recorded_ms`; the game validates with `stock_ms` |
| `map_world` | the map as `world` builds and runs it: the mod `tmunlimiter`, with its `version` if that is known |
| `map_file` | the player's own file of the map, which holds more of it than the replay |
| `race_clock` | the map open for `recorded_ms` before the race; without `recorded_ms`: for long |
| `recording_clock` | the clock of the server that recorded it at `recorded_ms` as the race started |
| `frame_times` | frames drawn at other times than one per tick |
| `random_numbers` | the random numbers that the map's scripts drew |
| `script_state` | what an earlier try left to the map's scripts |
| `puzzle_map` | the blocks that the player placed on a Puzzle map, as the replay has them; the game says neither valid nor invalid of such replays |

Each kind comes at most once, and only when the replay is not valid without it.

Instead of `wrong_simulation` the reason says more when the file itself shows
more: `state_reloaded` (`at_ms`: the recorded car jumps, without a respawn,
back to a state it had before, because another program loaded a saved one),
`position_written` (`at_ms`: it jumps, without a respawn, to another place,
which the game itself does not do) or `other_game_version` (`version`: recorded
with a version from before the game's release. That is the likely cause, not a
shown one: those versions are not available to repeat the race with).

The report also has the environment, car, mode, replay provenance, whether
inputs match the ghost, expected and simulated results, trajectory counts,
maximum deviation and the first divergence. For scripted replays, the CLI also
prints the classification to stderr.

## Validation library

```cpp
#include <forevervalidator/native.h>
#include <forevervalidator/validation.h>

#include <utility>

using namespace forevervalidator;

void validateOneReplay() {
    auto source = OpenInstalledPackDirectory(
        "/path/to/TmUnitedForever/Packs");
    if (!source) {
        return; // Inspect source.Error().
    }

    auto context = CreateValidationContext(std::move(source).Value());
    auto replay = ReadNativeReplayFile(
        "run.Replay.Gbx", {"run.Replay.Gbx"});
    if (!context || !replay) {
        return;
    }

    auto report = ValidateReplay(
        context.Value(),
        {replay.Value().data(), replay.Value().size()},
        {"run.Replay.Gbx"});
}
```

Every call returns a typed `Result<T>`. A context caches pack and car data, so
reuse it across replays from any environment. Assets can also come from memory
(`AssetProvider`, `CreateAssetSource`). `ValidationOptions::backend` picks the
backend per call; `ValidateReplayBatch` runs an ordered list of replays and
keeps a report or error for each one.

```text
libforevervalidator_core.a    validation and simulation
libforevervalidator_json.a    JSON reports
libforevervalidator_native.a  files and pack directories
forevervalidator              command line
```

## Building

### Linux

Needs GNU Make, a C++17 compiler, and the zlib and OpenSSL libcrypto
development files:

```sh
make -j"$(nproc)"
```

Output: `build/native/forevervalidator` and the three libraries.

### Profile feedback

GCC, clang and clang-cl can record what the program runs most and arrange its
code for that. On the optimized CPU backend a simulated tick gets a few percent
faster; results stay the same. Four steps with CMake, in one build folder:

```sh
cmake -S . -B build/profile -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOREVERVALIDATOR_PROFILE=GENERATE \
  -DFOREVERVALIDATOR_PROFILE_PACKS="/path/to/Packs" \
  -DFOREVERVALIDATOR_PROFILE_REPLAYS="/path/to/stadium;/path/to/others"
cmake --build build/profile
cmake --build build/profile --target forevervalidator-profile-train
cmake -B build/profile -DFOREVERVALIDATOR_PROFILE=USE && cmake --build build/profile
```

The training takes `FOREVERVALIDATOR_PROFILE_COUNT` replays (default 12) from
each folder and runs them on every instruction set that the processor has: as
recorded, one tick at a time as a search does, and with random inputs. It merges
the counts so that loading does not drown the ticks. The profile lies in
`FOREVERVALIDATOR_PROFILE_DIR` (default: `profile` in the build folder). It
belongs to one compiler version, to the path of the sources and to the code it
was made from: train again when one of them changes. Clang and clang-cl need their profile runtime and
`llvm-profdata`; their ThinLTO, on by default, needs lld. MSVC's own compiler is not supported.

### GPU backends

The GPU backends build with CMake:

```sh
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFOREVERVALIDATOR_ENABLE_CUDA=ON
cmake --build build/gpu
```

| Backend | Switch | Needs |
| --- | --- | --- |
| Vulkan | `FOREVERVALIDATOR_ENABLE_VULKAN`, on by default | Vulkan headers and loader, Python 3 (the SPIR-V shaders are prebuilt) |
| CUDA | `FOREVERVALIDATOR_ENABLE_CUDA` | CUDA toolkit, GPU with compute capability 5.0 or newer (7.5 for the fast search kernel) |
| HIP (AMD) | `FOREVERVALIDATOR_ENABLE_HIP` | ROCm/HIP, CMake 3.30 or newer |

Never build with `-ffast-math` or FMA contraction: exact results depend on
exact float arithmetic.

A GPU that also shows the desktop waits for each launch to end before it draws
(AMD on Windows), and Windows resets one that a launch holds about 2 s. With a
search session's `launchMilliseconds`, each CUDA/HIP launch runs the
candidates on until about that long has passed and the next resumes them where
they stopped, with the same results as one launch.

### Windows

The [release](https://github.com/Skycrafter-dev/ForeverValidator/releases)
has a ready-to-run 64-bit `.exe`. To build it yourself, run this in PowerShell
from the repository:

```powershell
.\build-windows.bat
```

It downloads pinned, checksum-verified build tools and sources, then writes
`dist\forevervalidator.exe`. No admin rights, package manager or compiler
needed; downloads are cached for later builds.

Cross-building from Linux needs MinGW-w64, `curl`, `perl`, `tar` and
`sha256sum`:

```sh
JOBS="$(nproc)" make -j"$(nproc)" windows
```

This builds static OpenSSL 3.5.7 and zlib 1.3.2 from checksum-verified
sources and writes `build/windows/forevervalidator.exe`, with no MinGW DLLs
needed at run time.

Built with clang or clang-cl, the optimized CPU backend's functions call each
other in the convention of the other systems, which saves fewer registers. If
such a build gives wrong results or stops, try the CMake option
`-DFOREVERVALIDATOR_WINDOWS_TICK_CALL=OFF`: the ordinary convention, 1 to 2%
slower.

### Docker

```sh
docker build -t forevervalidator .

docker run --rm \
  -v "/path/to/TmUnitedForever/Packs:/packs:ro" \
  -v "/path/to/replays:/replays:ro" \
  -v "/path/to/results:/results" \
  forevervalidator --pak-dir /packs --out-dir /results /replays
```

The container runs as a non-root user: make `/results` writable for it, or add
`--user "$(id -u):$(id -g)"`.

## Repository layout

```text
include/forevervalidator  public API
src/app/cli               command line
src/validation            validation and JSON reports
src/simulation            controls, simulation runtime, CPU and GPU backends
src/engine                game physics and scene runtime
src/format                replay, GBX, pack, tuning and solid decoding
src/platform/native       files and pack directories
tests                     tests
tools                     generators for the HIP sources and Vulkan shaders
```

## License

MIT, see [LICENSE](LICENSE). If you use this code, keep the copyright notice.

Development was accelerated with LLM assistance.
