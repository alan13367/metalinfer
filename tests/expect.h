#pragma once
#include <cstdio>
#include <sstream>
#include <string>

/// A minimal test helper: EXPECT_EQ reports differences, finish() the result.
inline int failures = 0, checks = 0;

template <class A, class B> void expectEq(const A& got, const B& want, const char* what, const char* file, int line) {
    checks++;
    if (got == want) return;
    failures++;
    std::ostringstream s;
    s << std::boolalpha << file << ":" << line << ": " << what << "\n    got:  " << got << "\n    want: " << want << "\n";
    fputs(s.str().c_str(), stderr);
}
#define EXPECT_EQ(got, want) expectEq((got), (want), #got, __FILE__, __LINE__)
#define EXPECT_THROWS(expression) \
    do { bool threw = false; try { (void)(expression); } catch (const std::exception&) { threw = true; } \
         expectEq(threw, true, "throws: " #expression, __FILE__, __LINE__); } while (0)

inline int finish(const char* name) {
    printf("%-14s %d checks, %d failed\n", name, checks, failures);
    return failures ? 1 : 0;
}
