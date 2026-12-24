// ThreadSanitizer target for the SPSC ring. Checked both ways (steps/08 README):
// the real ring runs clean; the same ring with head_ stored/loaded "relaxed" instead of
// release/acquire makes TSan report a data race on the slot and exit non-zero.
// (A ring of plain longs: TSan reliably sees each slot access. With a large struct
// payload the copy went through paths where this TSan build did not flag the race.)
#include <cstdio>
#include <thread>

#include "rt/spsc.hpp"

rt::SpscRing<long, 4> ring;  // namespace scope, tiny: constant full/empty races

int main() {
    const long N = 200000;
    std::thread prod([] {
        for (long i = 0; i < N;)
            if (ring.push(i)) ++i;
    });
    long expect = 0, x = 0;
    int bad = 0;
    while (expect < N)
        if (ring.pop(x)) bad |= (x != expect++);
    prod.join();
    if (bad) {
        std::fprintf(stderr, "out of order / lost item\n");
        return 1;
    }
    std::puts("ok spsc under ThreadSanitizer");
    return 0;
}
