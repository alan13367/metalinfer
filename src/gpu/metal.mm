#include "gpu/metal.h"
#include <algorithm>

Metal& Metal::get() {
    static Metal m;
    return m;
}

void Metal::init(const char* source, size_t len) {
    if (dev) return;
    dev = MTLCreateSystemDefaultDevice();
    check(dev != nil, "no Metal device");
    NSError* err = nil;
    MTLCompileOptions* opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_2;
    opts.mathMode = MTLMathModeFast;
    NSString* src = [[NSString alloc] initWithBytes:source length:len encoding:NSUTF8StringEncoding];
    lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) die(std::string("Metal compile failed:\n") + (err ? [[err localizedDescription] UTF8String] : "unknown"));
    MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
    d.initialCapacity = 1024;
    resident = [dev newResidencySetWithDescriptor:d error:&err];
    check(resident != nil, "residency set");
    newQueue();
    event = [dev newSharedEvent];
    check(event != nil, "shared event");
}

void Metal::newQueue() {
    queue = [dev newCommandQueueWithMaxCommandBufferCount:2048];   // a chunk shared with the Neural Engine takes hundreds
    check(queue != nil, "no command queue");
    [queue addResidencySet:resident];
}

Pipe Metal::pipe(const std::string& name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!fn) die("missing kernel function: " + name);
    NSError* err = nil;
    Pipe ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) die("pipeline " + name + ": " + (err ? [[err localizedDescription] UTF8String] : "?"));
    check(ps.threadExecutionWidth == 32, "unexpected SIMD width for " + name);
    pipes[name] = ps;
    return ps;
}

id<MTLBuffer> Metal::alloc(size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:(bytes + 255) / 256 * 256 options:MTLResourceStorageModeShared];
    if (!b) die("buffer alloc failed for " + std::to_string(bytes) + " bytes");
    std::lock_guard<std::mutex> lock(residentLock);
    [resident addAllocation:b];
    return b;
}

MBuf Metal::allocNow(size_t bytes) {
    MBuf b(alloc(bytes));
    std::lock_guard<std::mutex> lock(residentLock);
    [resident commit];
    return b;
}

MBuf Metal::wrap(void* p, size_t bytes) {
    const size_t page = getpagesize();
    id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:p length:(bytes + page - 1) / page * page options:MTLResourceStorageModeShared deallocator:nil];
    check(b != nil, "cannot share memory with the GPU");
    std::lock_guard<std::mutex> lock(residentLock);
    [resident addAllocation:b];
    [resident commit];
    return b;
}

void Metal::release(MBuf& b) {
    if (!b.valid()) return;
    std::lock_guard<std::mutex> lock(residentLock);
    [resident removeAllocation:b.b];
    [resident commit];
    b = MBuf();
}

void Metal::release(const std::vector<id<MTLBuffer>>& gone, bool idle) {
    std::lock_guard<std::mutex> lock(residentLock);
    for (id<MTLBuffer> b : gone) [resident removeAllocation:b];
    [resident commit];
    if (idle) [resident endResidency];
}

void Metal::wire() {
    std::lock_guard<std::mutex> lock(residentLock);
    [resident commit];
    [resident requestResidency];
}

void Cmd::begin() {
    cb = [Metal::get().queue commandBufferWithUnretainedReferences];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    check(enc != nil, "compute encoder");
    dirty = false;
}

void Cmd::split() {
    commit();
    parts.push_back(cb);
    begin();
}

void Cmd::cut() {
    finish();
    parts.push_back(cb);
    begin();
}

void Cmd::start() {
    for (id<MTLCommandBuffer> b : parts) if (b.status == MTLCommandBufferStatusNotEnqueued) [b commit];
}

void Cmd::signalEvent(id<MTLSharedEvent> ev, uint64_t value) {
    finish();
    [cb encodeSignalEvent:ev value:value];
    split();
}

void Cmd::splitHeld(std::function<void(id<MTLCommandBuffer>)> f) {
    split();
    submit = std::move(f);
}

void Cmd::finish() {
    if (enc) [enc endEncoding];
    enc = nil;
}

void Cmd::commit() {
    finish();
    if (cb.status != MTLCommandBufferStatusNotEnqueued) return;
    if (!submit) return [cb commit];
    [cb enqueue];
    std::exchange(submit, nullptr)(cb);
}

void Cmd::wait() {
    commit();
    [cb waitUntilCompleted];
    parts.push_back(cb);
    for (auto& p : parts) {
        if (!p.error) continue;
        Metal::get().newQueue();
        die(std::string("metal error: ") + [[p.error localizedDescription] UTF8String]);
    }
    parts.clear();
}

void Cmd::commitSignal() {
    Metal& m = Metal::get();
    finish();
    signal = ++m.eventValue;
    [cb encodeSignalEvent:m.event value:signal];
    [cb commit];
}

uint64_t Cmd::splitSignal() {
    Metal& m = Metal::get();
    const uint64_t value = ++m.eventValue;
    signalEvent(m.event, value);
    return value;
}

bool Cmd::failed() const {
    auto bad = [](id<MTLCommandBuffer> b) { return b.status == MTLCommandBufferStatusError; };
    return bad(cb) || std::any_of(parts.begin(), parts.end(), bad);
}

bool Cmd::waitSignal(double until, uint64_t value) {
    id<MTLSharedEvent> ev = Metal::get().event;
    const double left = until - nowSec();
    if (left > 0.0005) usleep((useconds_t)(left * 1e6));
    if (ev.signaledValue >= value) return false;
    for (uint32_t i = 1; ev.signaledValue < value; i++) {
        __builtin_arm_wfe();   // dozes ~1 us per round
        if (i % 1024 == 0 && failed()) wait();
    }
    return true;
}
