#include "platform/native/player_block_files.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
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

void ReadFolder(const fs::path &folder,
                int depth,
                const std::function<void(ByteView file)> &add) {
    constexpr int maximumDepth = 16;
    if (depth > maximumDepth) return;
    for (const fs::path &entry : Entries(folder)) {
        if (IsFolder(entry)) {
            ReadFolder(entry, depth + 1, add);
        } else if (LowerCaseName(entry) == "model.block.gbx") {
            ReadFile(entry, add);
        }
    }
}

}  // namespace

std::vector<fs::path> FindBlockFolders(const fs::path &packDirectory) {
    const fs::path gameDirectory = packDirectory.parent_path();
    const std::vector<std::string> names = DocumentNames(gameDirectory);
    std::vector<fs::path> found;
    for (const fs::path &documents : DocumentFolders(gameDirectory)) {
        for (const std::string &name : names) {
            for (const fs::path &entry : Entries(documents / name)) {
                if (LowerCaseName(entry) != "blocks" || !IsFolder(entry)) {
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
    for (const fs::path &folder : folders) ReadFolder(folder, 0, add);
}

}  // namespace forevervalidator::native_detail
