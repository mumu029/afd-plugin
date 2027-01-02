// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
#include <cassert>
#include <functional>
#include <stdexcept>
#include <string>

#include "acl/acl_rt.h"
#include "torch_npu/csrc/framework/OpCommand.h"

extern "C" int afd_layered_enqueue_v2(
    void*, void*, void*, void*, void*, void*, void*, void*, void*, int);

// Link the real host stub and bridge, with no device work or queue thread.
namespace {
struct Scenario {
    bool deferred;
    int failAt;
    int launches = 0;
    std::function<int()> pending;
};

Scenario& Current() {
    static Scenario test{};
    return test;
}
}  // namespace

extern "C" aclError __wrap_aclrtGetFuncBySymbol(const void* symbol, aclrtFuncHandle* handle) {
    *handle = const_cast<void*>(symbol);
    return ACL_SUCCESS;
}

extern "C" aclError __wrap_aclrtLaunchKernelWithArgsArray(
    void*, uint32_t, aclrtStream, aclrtLaunchKernelCfg*, void**) {
    auto& test = Current();
    return ++test.launches == test.failAt ? ACL_ERROR_INVALID_PARAM : ACL_SUCCESS;
}

void at_npu::native::OpCommand::RunOpApiV2(
    const std::string&, const std::function<int()>& fn, bool sync) {
    assert(!sync);
    if (Current().deferred) {
        Current().pending = fn;
    } else {
        fn();
    }
}

int main() {
    for (bool deferred : {false, true}) {
        for (int failAt : {0, 1, 2}) {
            auto& test = Current();
            test = {deferred, failAt};
            int result = afd_layered_enqueue_v2(
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 256);
            if (deferred) {
                assert(result == 0 && test.launches == 0 && test.pending);
                try {
                    result = test.pending();
                    assert(failAt == 0);
                } catch (const std::runtime_error& error) {
                    assert(std::string(error.what()).find(std::to_string(ACL_ERROR_INVALID_PARAM))
                           != std::string::npos);
                    result = -1;
                }
            }
            assert(result == (failAt ? -1 : 0));
            assert(test.launches == (failAt == 1 ? 1 : 2));
        }
    }
}
