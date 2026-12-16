#pragma once
#include "base/common.h"
#include <Metal/Metal.h>
#include <unordered_map>
#include <initializer_list>
#include <string>
#include <vector>

struct MBuf {
    id<MTLBuffer> b = nil;
    size_t off = 0;
    MBuf() = default;
    MBuf(id<MTLBuffer> bb, size_t o = 0) : b(bb), off(o) {}
    void* host() const { return (char*)[b contents] + off; }
    bool valid() const { return b != nil; }
    MBuf at(size_t bytes) const { return MBuf(b, off + bytes); }
};

typedef id<MTLComputePipelineState> Pipe;

/// An int argument: either a literal, or read from a buffer when the GPU runs
/// the pass (so a pass can be encoded before the value is known).
struct Arg {
    int v = 0;
    MBuf b;
    Arg(int x) : v(x) {}
    Arg(MBuf x) : b(x) {}
};

struct Metal {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLResidencySet> resident = nil;
    id<MTLSharedEvent> event = nil;
    uint64_t eventValue = 0;
    std::unordered_map<std::string, Pipe> pipes;

    static Metal& get();
    void init(const char* kernelSource, size_t kernelLen);
    Pipe pipe(const std::string& name);
    /// Shared buffer, zero-filled, kept resident for the life of the process
    /// once wire() has run.
    id<MTLBuffer> alloc(size_t bytes);
    void wire();
    /// macOS unwires the memory a few seconds after the GPU goes idle and may
    /// then compress it, which makes the next pass slow. Renewing this about
    /// twice a second prevents that.
    void holdResident() { [resident requestResidency]; }
    /// Same for buffers that come and go: resident right away, until release().
    MBuf allocNow(size_t bytes);
    void release(MBuf& b);
    /// Takes these out of the resident set, and lets macOS reclaim the rest.
    void release(const std::vector<id<MTLBuffer>>& gone);
};

/// Compute encoder in concurrent mode: dispatches may overlap until barrier().
struct Cmd {
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    Pipe only = nil;      // profiling: drop every dispatch of another pipeline
    bool dirty = false;   // dispatches since the last barrier
    uint64_t signal = 0;
    std::vector<id<MTLCommandBuffer>> parts;   // earlier command buffers of this job

    void begin();
    /// Submits what is encoded so far and continues in a new command buffer.
    void split();
    /// Binds `bufs` at 0..n-1 and `ints` right after them, then dispatches
    /// `groups` threadgroups of `simds` simdgroups.
    void run(Pipe p, std::initializer_list<MBuf> bufs, std::initializer_list<Arg> ints, size_t groups, int simds) {
        bind(p, bufs, ints);
        groupsOf(p, groups, simds);
    }
    void groupsOf(Pipe p, size_t groups, int simds) {
        if (only && p != only) return;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(32 * simds, 1, 1)];
        dirty = true;
    }
    void threads(Pipe p, size_t x, size_t y, int tg) {
        if (only && p != only) return;
        [enc dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        dirty = true;
    }
    void bind(Pipe p, std::initializer_list<MBuf> bufs, std::initializer_list<Arg> ints) {
        [enc setComputePipelineState:p];
        int i = 0;
        for (auto& b : bufs) [enc setBuffer:b.b offset:b.off atIndex:i++];
        for (auto& a : ints) {
            if (a.b.valid()) [enc setBuffer:a.b.b offset:a.b.off atIndex:i++];
            else [enc setBytes:&a.v length:4 atIndex:i++];
        }
    }
    void groups2(Pipe p, size_t x, size_t y, int simds) {
        if (only && p != only) return;
        [enc dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(32 * simds, 1, 1)];
        dirty = true;
    }
    void indirect(Pipe p, MBuf args, int simds) {
        if (only && p != only) return;
        [enc dispatchThreadgroupsWithIndirectBuffer:args.b indirectBufferOffset:args.off
                               threadsPerThreadgroup:MTLSizeMake(32 * simds, 1, 1)];
        dirty = true;
    }
    void barrier() {
        if (dirty) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        dirty = false;
    }
    void finish();                      // end encoding
    void commit();
    void wait();
    /// commit() plus an event the CPU can poll. waitSignal() sleeps until
    /// `until`, then polls, which avoids the wake-up latency of wait(). Returns
    /// false if the GPU was already done when the sleep ended.
    void commitSignal();
    bool waitSignal(double until);
    double gpuSeconds() const { return cb.GPUEndTime - cb.GPUStartTime; }
};
