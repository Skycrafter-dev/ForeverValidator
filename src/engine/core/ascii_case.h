#pragma once

// Lower-cases the ASCII letters only, whatever the process's locale is. The C
// library's tolower follows LC_CTYPE, which Qt sets from the environment on
// Linux: under a Turkish locale it leaves 'I' as it is.
constexpr char AsciiToLower(char character) {
    return character >= 'A' && character <= 'Z'
            ? static_cast<char>(character - 'A' + 'a')
            : character;
}
