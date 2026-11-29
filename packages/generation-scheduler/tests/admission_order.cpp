#include "sglang/runtime/execution/batch_admission_order.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>

namespace {

[[noreturn]] void fail(const char* message) {
    std::cerr << message << '\n';
    std::exit(EXIT_FAILURE);
}

void require(bool condition, const char* message) {
    if (!condition) {
        fail(message);
    }
}

void check_order() {
    sglang::BatchAdmissionOrder order(4);
    order.admitted(9);
    require(std::ranges::equal(order, std::array{0, 1, 2, 3}), "An absent slot changed order");
    order.admitted(1);
    require(std::ranges::equal(order, std::array{0, 2, 3, 1}), "Admission changed peer order");
    order.admitted(0);
    require(std::ranges::equal(order, std::array{2, 3, 1, 0}), "Admission did not rotate queue");
}

}

int main() {
    check_order();
    std::puts("PASS stable scheduler admission order");
}
