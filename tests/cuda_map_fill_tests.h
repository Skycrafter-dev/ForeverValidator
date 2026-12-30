#pragma once

#include <cstdint>

// Lets the card fill some blocks of a scene's map table and compares every cell (cuda_map_fill_tests.cu). crowded: more blocks with more than 1,024 pieces.
bool CheckFilledBlocks(const void *packedScene, const void *packedConfiguration, std::uint32_t blocks, std::uint32_t seed, std::uint32_t &crowded);
