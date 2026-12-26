#include "platform/native/player_game_files.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shlobj.h>
#endif

namespace forevervalidator::native_detail {
namespace {

namespace fs = std::filesystem;

std::string LowerCase(std::string text) {
    for (char &letter : text) {
        if (letter >= 'A' && letter <= 'Z') {
            letter = static_cast<char>(letter - 'A' + 'a');
        }
    }
    return text;
}

std::string LowerCaseName(const fs::path &path) {
    return LowerCase(path.filename().u8string());
}

// What a folder holds, in alphabetical order whatever the case, as Windows
// lists it. Nothing for one that cannot be read.
std::vector<fs::path> Entries(const fs::path &folder) {
    std::vector<std::pair<std::string, fs::path>> entries;
    std::error_code error;
    for (fs::directory_iterator next(folder, error), end;
         !error && next != end; next.increment(error)) {
        entries.emplace_back(LowerCaseName(next->path()), next->path());
    }
    std::sort(entries.begin(), entries.end());
    std::vector<fs::path> paths;
    paths.reserve(entries.size());
    for (auto &entry : entries) paths.push_back(std::move(entry.second));
    return paths;
}

bool IsFolder(const fs::path &path) {
    std::error_code error;
    return fs::is_directory(path, error);
}

// The names the game's documents folder can have, that of this game first.
std::vector<std::string> DocumentNames(const fs::path &gameDirectory) {
    std::vector<std::string> names;
    std::ifstream settings(gameDirectory / "Nadeo.ini");
    constexpr std::string_view key = "usersubdir=";
    for (std::string line; std::getline(settings, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (line.size() > key.size() &&
            LowerCase(line.substr(0u, key.size())) == key) {
            names.push_back(line.substr(key.size()));
            break;
        }
    }
    for (const char *name : {"TmForever", "TrackMania"}) {
        if (std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    }
    return names;
}

#ifdef _WIN32

std::vector<fs::path> DocumentFolders(const fs::path &) {
    std::vector<fs::path> folders;
    wchar_t *documents = nullptr;
    if (SUCCEEDED(SHGetKnownFolderPath(FOLDERID_Documents, KF_FLAG_DONT_VERIFY,
                                       nullptr, &documents))) {
        folders.emplace_back(documents);
    }
    CoTaskMemFree(documents);
    return folders;
}

#else

void AddPrefix(const fs::path &prefix, std::vector<fs::path> &folders) {
    for (const fs::path &user : Entries(prefix / "drive_c" / "users")) {
        if (LowerCaseName(user) == "public") continue;
        folders.push_back(user / "Documents");
        folders.push_back(user / "My Documents");
    }
}

std::vector<fs::path> DocumentFolders(const fs::path &gameDirectory) {
    std::vector<fs::path> folders;
    for (fs::path at = gameDirectory; at.has_relative_path();
         at = at.parent_path()) {
        const std::string name = LowerCaseName(at);
        if (name == "drive_c") AddPrefix(at.parent_path(), folders);
        if (name == "steamapps") {
            for (const fs::path &game : Entries(at / "compatdata")) {
                AddPrefix(game / "pfx", folders);
            }
        }
    }
    if (const char *prefix = std::getenv("WINEPREFIX")) {
        AddPrefix(prefix, folders);
    }
    if (const char *home = std::getenv("HOME")) {
        AddPrefix(fs::path(home) / ".wine", folders);
        folders.push_back(fs::path(home) / "Documents");
    }
    return folders;
}

#endif

void ReadFile(const fs::path &path,
              const std::function<void(ByteView file)> &add) {
    constexpr std::streamoff maximumSize = 64 << 20;
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = stream ? std::streamoff(stream.tellg()) : 0;
    if (size <= 0 || size > maximumSize) return;
    stream.seekg(0, std::ios::beg);
    AssetBytes bytes(static_cast<std::size_t>(size));
    if (stream.read(reinterpret_cast<char *>(bytes.data()), size)) {
        add({bytes.data(), bytes.size()});
    }
}

// Every file of the folder and of those in it whose name, in lower case, ends
// with `ending`.
void ForEachFile(const fs::path &folder,
                 std::string_view ending,
                 const std::function<void(const fs::path &file)> &use,
                 int depth = 0) {
    constexpr int maximumDepth = 16;
    if (depth > maximumDepth) return;
    for (const fs::path &entry : Entries(folder)) {
        if (IsFolder(entry)) {
            ForEachFile(entry, ending, use, depth + 1);
            continue;
        }
        const std::string name = LowerCaseName(entry);
        if (name.size() >= ending.size() &&
            name.compare(name.size() - ending.size(), ending.size(), ending) ==
                    0) {
            use(entry);
        }
    }
}

// The identifier in the header of a map file; empty when it has none.
std::string MapIdentifierOf(const fs::path &file) {
    constexpr std::streamsize headerSize = 4096;
    constexpr std::string_view before = "<ident uid=\"";
    std::string header(static_cast<std::size_t>(headerSize), '\0');
    std::ifstream stream(file, std::ios::binary);
    stream.read(header.data(), headerSize);
    header.resize(static_cast<std::size_t>(stream.gcount()));
    const std::size_t start = header.find(before);
    if (start == std::string::npos) return {};
    const std::size_t end = header.find('"', start + before.size());
    if (end == std::string::npos) return {};
    return header.substr(start + before.size(), end - start - before.size());
}

// The identifiers of the player's maps, so that a folder with thousands of them
// is only read once.
class MapIdentifiers {
public:
    std::string Of(const fs::path &file) {
        std::error_code error;
        Known entry;
        entry.size = fs::file_size(file, error);
        if (error) return {};
        entry.time = fs::last_write_time(file, error);
        if (error) return {};
        const std::lock_guard<std::mutex> lock(mutex_);
        Known &known = files_[file.native()];
        if (known.size != entry.size || known.time != entry.time) {
            entry.identifier = MapIdentifierOf(file);
            known = std::move(entry);
        }
        return known.identifier;
    }

private:
    struct Known {
        std::uintmax_t size = 0u;
        fs::file_time_type time{};
        std::string identifier;
    };
    std::mutex mutex_;
    std::unordered_map<fs::path::string_type, Known> files_;
};

}  // namespace

std::vector<fs::path> FindPlayerFolders(const fs::path &packDirectory,
                                        const std::string &name) {
    const std::string wanted = LowerCase(name);
    const fs::path gameDirectory = packDirectory.parent_path();
    const std::vector<std::string> names = DocumentNames(gameDirectory);
    std::vector<fs::path> found;
    for (const fs::path &documents : DocumentFolders(gameDirectory)) {
        for (const std::string &game : names) {
            for (const fs::path &entry : Entries(documents / game)) {
                if (LowerCaseName(entry) != wanted || !IsFolder(entry)) {
                    continue;
                }
                std::error_code error;
                fs::path folder = fs::canonical(entry, error);
                if (!error && std::find(found.begin(), found.end(), folder) ==
                                      found.end()) {
                    found.push_back(std::move(folder));
                }
            }
        }
    }
    return found;
}

void ReadBlockFiles(const std::vector<fs::path> &folders,
                    const std::function<void(ByteView file)> &add) {
    for (const fs::path &folder : folders) {
        ForEachFile(folder, "model.block.gbx", [&](const fs::path &file) {
            if (LowerCaseName(file) == "model.block.gbx") ReadFile(file, add);
        });
    }
}

bool HasBlockTexture(const std::vector<fs::path> &folders,
                     const std::string &name) {
    for (const fs::path &folder : folders) {
        for (const fs::path &entry : Entries(folder)) {
            if (LowerCaseName(entry) != "textures" || !IsFolder(entry)) {
                continue;
            }
            for (const fs::path &file : Entries(entry)) {
                if (file.filename().u8string() == name && !IsFolder(file)) {
                    return true;
                }
            }
        }
    }
    return false;
}

void ReadMapFiles(const std::vector<fs::path> &folders,
                  const std::string &mapIdentifier,
                  const std::function<void(ByteView file,
                                           const std::string &path)> &add) {
    static MapIdentifiers identifiers;
    if (mapIdentifier.empty()) return;
    for (const fs::path &folder : folders) {
        ForEachFile(folder, ".challenge.gbx", [&](const fs::path &file) {
            if (identifiers.Of(file) != mapIdentifier) return;
            ReadFile(file, [&](ByteView bytes) { add(bytes, file.u8string()); });
        });
    }
}

}  // namespace forevervalidator::native_detail
