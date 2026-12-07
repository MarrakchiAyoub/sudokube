// usage: harness <solver: jsolve|tdoku_basic> <reps> < puzzles ; prints: puzzle,ns_per_solve,guesses,solution
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <csetjmp>
#include <csignal>
#include <unistd.h>
#include <cstdint>
#include <iostream>
extern "C" { int JSolve(const char*, char*, int); size_t JSolve_guesses = 0; }
extern "C" { size_t TdokuSolverBasic(const char*, size_t, uint32_t, char*, size_t*); }
static sigjmp_buf jb;
static void on_alarm(int) { siglongjmp(jb, 1); }
int main(int argc, char** argv) {
    std::string which = argv[1]; int reps = atoi(argv[2]);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() < 81 || line[0] == '#') continue;
        std::string p = line.substr(0, 81);
        for (auto& ch : p) if (ch == '0') ch = '.';
        char sol[128] = {0}; size_t guesses = 0; size_t cnt = 0;
        auto run = [&]() {
            if (which == "jsolve") cnt = JSolve(p.c_str(), sol, 1);
            else cnt = TdokuSolverBasic(p.c_str(), 1, 0, sol, &guesses);
        };
        signal(SIGALRM, on_alarm);
        if (sigsetjmp(jb, 1)) { printf("%s,-1,-1,0,\n", p.c_str()); fflush(stdout); continue; }
        ualarm(2000000, 0);  // 2 s cap per puzzle (first run); timing loop below only runs if this one finished
        JSolve_guesses = 0; run(); ualarm(0, 0); if (which == "jsolve") guesses = JSolve_guesses;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; i++) run();
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
        printf("%s,%.0f,%zu,%zu,%.81s\n", p.c_str(), ns, guesses, cnt, sol);
    }
}
