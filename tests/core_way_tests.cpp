// Which way a search's cars find their contacts (core/core_way.h), with cards that are made up here: the table has to be tried only when the search
// has run long enough, taken only when it is a tenth faster, and left again when it no longer is.
#include "simulation/backends/cuda/core/core_way.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

using forevervalidator::simulation::cuda::CoreWay;

namespace {
int failures = 0;
void Expect(bool is, const char *what) { if (!is) { std::printf("FAILED: %s\n", what); ++failures; } }

struct Card { double lists, table; };   // ticks a millisecond
struct Run { double byTable = 0.0, byLists = 0.0, milliseconds = 0.0; std::string way; };

// Batches of so many launches of 20 ms; the last one is not whole. places: a launch's rate depends on its place in the batch.
Run Drive(CoreWay &way, const Card &card, int batches, int launches, bool places = false, bool hasTable = true) {
    Run run;
    for (int b = 0; b < batches; ++b) {
        way.Begin();
        const bool wants = way.WantsTable();
        if (wants && !hasTable) way.Without();
        for (int i = 0; i < launches; ++i) {
            const bool byTable = wants && hasTable && way.Next(), whole = i + 1 != launches;
            const double milliseconds = whole ? 20.0 : 7.0, rate = (byTable ? card.table : card.lists) * (places ? 1.0 + 0.5 * i / launches : 1.0);
            (byTable ? run.byTable : run.byLists) += milliseconds;
            way.Over(byTable, whole, rate * milliseconds, milliseconds);
            run.milliseconds += milliseconds;
        }
    }
    run.way = way.Name();
    return run;
}
}  // namespace

int main() {
    { CoreWay way; const Run run = Drive(way, {1000.0, 2000.0}, 20, 6); Expect(run.byTable == 0.0 && run.way == "lists", "a short search makes no table"); }
    { CoreWay way; const Run run = Drive(way, {1000.0, 1500.0}, 500, 9); Expect(run.way == "table" && run.byTable > 0.75 * run.milliseconds, "a faster table is taken"); }
    { CoreWay way; const Run run = Drive(way, {1000.0, 200.0}, 500, 9); Expect(run.way == "lists" && run.byTable < 0.03 * run.milliseconds, "a slower one is not"); }
    { CoreWay way; const Run run = Drive(way, {1000.0, 1010.0}, 500, 9); Expect(run.way == "lists", "nor one that is hardly faster"); }
    { CoreWay way; const Run run = Drive(way, {1000.0, 1050.0}, 500, 9); Expect(run.way == "table", "one that is a little faster is"); }
    for (int launches = 2; launches <= 17; ++launches) {
        CoreWay faster, same;
        Expect(Drive(faster, {1000.0, 1200.0}, 400, launches, true).way == "table", ("faster, with places, launches " + std::to_string(launches)).c_str());
        Expect(Drive(same, {1000.0, 1000.0}, 400, launches, true).way == "lists", ("no faster, with places, launches " + std::to_string(launches)).c_str());
    }
    {   // the search goes on where the table is of no use any more, and later where it is again
        CoreWay way;
        Expect(Drive(way, {1000.0, 1500.0}, 200, 12).way == "table", "taken at first");
        Expect(Drive(way, {1000.0, 700.0}, 60, 12).way == "lists", "left when it is slower");
        Expect(Drive(way, {1000.0, 1500.0}, 1500, 12).way == "table", "tried again after a while");
    }
    { CoreWay way; const Run run = Drive(way, {1000.0, 0.0}, 2000, 6, false, false); Expect(run.way == "lists" && run.byTable == 0.0, "no table to be had"); }
    { CoreWay way; const Run run = Drive(way, {1000.0, 2000.0}, 5000, 1); Expect(run.way == "lists", "batches of one launch say nothing"); }
    {   // a table whose launches stand still
        CoreWay way(0.0);
        bool byTable = false;
        way.Over(false, true, 1.0, 20.0);
        for (int i = 0; i < 9 && !byTable; ++i) { way.Begin(); byTable = way.Next(); }
        way.Over(byTable, true, 1000000.0, 446.0);
        Expect(byTable && std::string(way.Name()) == "lists", "a launch that takes too long ends the trial");
    }
    // What the choice costs against the better one of the two fixed ones, in searches of two minutes: batches of 0.4 s and of 10 s, with a table that is
    // cold at first (its first 12 launches are half as fast) and takes a quarter of a second to make.
    for (const int launches : {20, 500}) for (const double table : {150.0, 300.0, 500.0, 700.0, 900.0, 1000.0, 1080.0, 1150.0, 1300.0, 2000.0}) {
        CoreWay way;
        double ticks = 0.0, milliseconds = 0.0; int cold = 0; bool made = false;
        while (milliseconds < 120000.0) {
            way.Begin();
            if (way.WantsTable() && !made) { made = true; milliseconds += 250.0; }
            if (!way.WantsTable() && made) { made = false; cold = 0; }
            for (int i = 0; i < launches; ++i) {
                const bool byTable = made && way.WantsTable() && way.Next();
                const double rate = byTable ? (cold++ < 12 ? 0.5 * table : table) : 1000.0;
                ticks += 20.0 * rate; milliseconds += 20.0;
                way.Over(byTable, i + 1 != launches, 20.0 * rate, 20.0);
            }
        }
        const double cost = 1.0 - ticks / (std::max(table, 1000.0) * milliseconds), most = table > 1000.0 ? 0.08 : 0.02;   // (the first four seconds go by the lists, and a table of a finish search is worth twice as much)
        std::printf("batches of %.1f s, the table %.2f times as fast: %.1f%% less than the better way\n", 0.02 * launches, table / 1000.0, 100.0 * cost);
        Expect(cost <= most, ("the cost of the choice, table " + std::to_string(table)).c_str());
    }
    {   // a trial that cost much is not made again soon
        CoreWay way(1000.0);
        double at = 0.0, ended = 0.0; bool again = false;
        while (at < 400000.0 && !again) {
            way.Begin();
            for (int i = 0; i < 30; ++i) {
                const bool byTable = way.WantsTable() && way.Next();
                const double milliseconds = byTable ? 90.0 : 30.0;   // (a table that is made all the time: a third of the speed)
                at += milliseconds; way.Over(byTable, true, 30000.0, milliseconds);
                if (byTable) { if (ended > 0.0 && at - ended > 5000.0) again = true; if (!again) ended = at; }
            }
        }
        Expect(ended > 0.0 && (!again || at - ended > 60000.0 + 30000.0), "a dear trial is made again later");
    }
    {   // sessions of one kind share what they know
        const CoreWay::Key key{{1u, 2u, 3u, 4u, 5u, 6u}};
        Drive(*CoreWay::Of(key), {1000.0, 1500.0}, 500, 9);
        Expect(std::string(CoreWay::Of(key)->Name()) == "table", "the next session goes on");
        for (std::uint64_t other = 10u; other < 40u; ++other) static_cast<void>(CoreWay::Of({{other}}));
        Expect(std::string(CoreWay::Of(key)->Name()) == "lists", "an old one is forgotten");
    }
    std::printf(failures == 0 ? "core way: all as expected\n" : "core way: %d failed\n", failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
