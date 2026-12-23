#pragma once

#include <cctype>
#include <clocale>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#if !defined(_WIN32)
#include <unistd.h>
#endif

// Switches the C library's character category to Turkish, where tolower('I')
// is not 'i', and puts it back when it ends. Where no Turkish locale is
// installed, one is compiled into a temporary folder from the system's locale
// sources (localedef, about a second).
class TurkishLocaleGuard final {
public:
    TurkishLocaleGuard() {
        if (const char *const current = std::setlocale(LC_CTYPE, nullptr)) {
            original_ = current;
        }
    }
    TurkishLocaleGuard(const TurkishLocaleGuard &) = delete;
    TurkishLocaleGuard &operator=(const TurkishLocaleGuard &) = delete;

    ~TurkishLocaleGuard() {
        if (!original_.empty()) std::setlocale(LC_CTYPE, original_.c_str());
#if !defined(_WIN32)
        if (!folder_.empty()) {
            if (previousPath_.empty()) ::unsetenv("LOCPATH");
            else ::setenv("LOCPATH", previousPath_.c_str(), 1);
            std::error_code ignored;
            std::filesystem::remove_all(folder_, ignored);
        }
#endif
    }

    bool Activate() {
        for (const char *const name : {"tr_TR.UTF-8", "tr_TR.utf8", "tr-TR",
                                       "Turkish_Turkey.1254"}) {
            if (Select(name)) return true;
        }
#if !defined(_WIN32)
        std::string folder =
                (std::filesystem::temp_directory_path() / "turkish-XXXXXX")
                        .string();
        if (::mkdtemp(folder.data()) == nullptr) return false;
        folder_ = folder;
        if (const char *const path = std::getenv("LOCPATH")) {
            previousPath_ = path;
        }
        // localedef also fails on mere warnings: the locale itself decides.
        const std::string command = "localedef -i tr_TR -f UTF-8 '" + folder +
                "/tr_TR.UTF-8' >/dev/null 2>&1";
        const int ignoredResult = std::system(command.c_str());
        (void)ignoredResult;
        ::setenv("LOCPATH", folder.c_str(), 1);
        return Select("tr_TR.UTF-8");
#else
        return false;
#endif
    }

private:
    static bool Select(const char *name) {
        return std::setlocale(LC_CTYPE, name) != nullptr &&
               std::tolower(static_cast<unsigned char>('I')) != 'i';
    }

    std::string original_;
    std::string folder_;
    std::string previousPath_;
};
