// Twin FV adapter: the blocks of a TMUnlimiter map that move (model/moving_blocks.h), from BuildCudaHostScene's scene. The
// world package leaves them out (compile_world.cpp) but for their actors and race triggers.
#ifndef TW_FV_COMPILE_MOVING_BLOCKS_H
#define TW_FV_COMPILE_MOVING_BLOCKS_H

#include <cstdint>
#include <string>
#include <vector>

#include "moving_blocks.h"
#include "tw_world_pack.h"

namespace forevervalidator::simulation {
struct CudaHostScene;
struct CudaHostStaticConfiguration;
}  // namespace forevervalidator::simulation

namespace tw::fv {

struct MovingBlockTables {
    MovingBlockTables() = default;
    MovingBlockTables(const MovingBlockTables &) = delete;
    MovingBlockTables &operator=(const MovingBlockTables &) = delete;

    std::vector<tw::model::MovingSurface> surfaces;
    std::vector<tw::model::BlockMover> movers;
    std::vector<tmunlimiter_motion::Key> keys;
    std::vector<GmIso4> links;
    std::vector<tw::model::MovingCell> cells;
    std::vector<tw::model::MovingTri> tris;
    std::vector<std::uint32_t> ticksWithoutFrame;
    tw::model::MovingBlocks blocks{};   // over these tables
};

// view: the package of the same scene. False with the reason in `diag`.
bool CompileMovingBlocks(const forevervalidator::simulation::CudaHostScene &scene,
                         const forevervalidator::simulation::CudaHostStaticConfiguration &config, const tw::world::WorldPackView &view,
                         MovingBlockTables *out, std::string *diag);

}  // namespace tw::fv

#endif
