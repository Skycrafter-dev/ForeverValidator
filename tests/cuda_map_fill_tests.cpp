// The map table's blocks as the card fills them (cuda/core/map_fill.cuh, on the card at hand) against the lists as map_fill.h says them, cell by cell: the
// wheels' names word for word; the body's names as sets, in the four parts that the cell's two planes say, with their boxes. The scenes are those of
// cuda_map_table_tests.cpp, which holds the lists themselves against the exact collision; one of them is crowded, with blocks of more than 1,024 pieces, whose body has a tree.
//
// Arguments: a seed and the number of blocks of each scene.

#include "simulation/backends/cuda/cuda_code_on_processor.h"
#include "cuda_map_table_scenes.h"
#include "cuda_map_fill_tests.h"

int main(int argc, char **argv) {
    const tmnf::simulation::DeterministicExecutionScope scope;
    gRandom.seed(argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 1u);
    const std::uint32_t blocks = argc > 2 ? static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 128u;
    bool good = true;
    std::uint32_t crowded = 0u;
    for (const bool other : {false, true}) {
        for (const double far : {0.0, 700.0, 8000.0}) {
            const bool dense = far == 700.0;
            std::vector<std::uint64_t> scene;
            if (!PackedScene({far, 0.1 * far, -0.7 * far}, scene, dense ? 3000u : 24u, dense ? 20.0 : 50.0)) { std::printf("no scene\n"); return 1; }
            const std::vector<std::uint64_t> configuration = Configuration(other);
            good = CheckFilledBlocks(scene.data(), configuration.data(), blocks, gRandom(), crowded) && good;
        }
    }
    if (crowded == 0u) { std::printf("no crowded block\n"); good = false; }
    std::printf("%s\n", good ? "ok" : "FAIL");
    return good ? 0 : 1;
}
