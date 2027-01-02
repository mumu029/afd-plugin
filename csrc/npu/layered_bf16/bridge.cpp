// SPDX-License-Identifier: MIT
#include "torch_npu/csrc/framework/OpCommand.h"
#include "acl/acl_rt.h"
#include <stdexcept>

extern "C" int run_layered(void*, void*, void*, void*, void*, void*, void*, void*, void*, int);
extern "C" const char* afd_layered_identity_v2() { return "910B3:v2:" AFD_BUILD_ID; }
extern "C" int afd_layered_enqueue_v2(void* stream, void* x, void* w13, void* w2, void* counts,
                       void* layer, void* scratch, void* act, void* out, int capacity) {
    try {
        at_npu::native::OpCommand::RunOpApiV2("AFDLayeredBF16", [=]() -> int {
            const int status = run_layered(stream, x, w13, w2, counts, layer,
                                           scratch, act, out, capacity);
            // In queue mode the caller has already returned. Fail the queue
            // callback itself so the existing worker fence observes the error.
            if (status != ACL_SUCCESS) {
                throw std::runtime_error("Layered BF16 launch failed, ACL error " +
                                         std::to_string(status));
            }
            return status;
        });
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "AFDLayeredBF16: %s\n", e.what());
        return -1;
    }
}
