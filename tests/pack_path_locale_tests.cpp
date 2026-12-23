#include "format/pack/installed/scene_descriptor_folder_paths.h"
#include "turkish_locale_guard.h"

#include <iostream>
#include <string>

namespace {

std::string Hashed(const char *path) {
    char selected[512] = {};
    return SceneDescriptorFolderPaths::HashPackSelectedPath(
                   path, selected, sizeof(selected))
            ? std::string(selected)
            : std::string();
}

}  // namespace

// The packs name their files by the hash of the lower-cased path: the same
// file must be found whatever the desktop's language is.
int main() {
    constexpr const char *paths[] = {
            "Island\\Media\\Solid\\IslandInflatable.Solid.Gbx",
            "Stadium\\Media\\Material\\StadiumINFO.Material.Gbx",
            "Stadium\\Mobil\\StadiumRoadIn.Mobil.Gbx",
    };
    std::string expected[3];
    for (int index = 0; index < 3; ++index) {
        expected[index] = Hashed(paths[index]);
        if (expected[index].empty()) {
            std::cerr << "no hashed name for " << paths[index] << '\n';
            return 1;
        }
    }
    if (Hashed("Island\\Media\\Solid\\islandinflatable.solid.gbx") !=
        expected[0]) {
        std::cerr << "a hashed name depends on letter case\n";
        return 1;
    }
    TurkishLocaleGuard locale;
    if (!locale.Activate()) {
        std::cerr << "no Turkish locale can be used here\n";
        return 77;
    }
    bool okay = true;
    for (int index = 0; index < 3; ++index) {
        if (Hashed(paths[index]) != expected[index]) {
            std::cerr << "a Turkish locale changes the hashed name of "
                      << paths[index] << '\n';
            okay = false;
        }
    }
    return okay ? 0 : 1;
}
