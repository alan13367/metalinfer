#include "gpu/ane.h"
#include <CoreVideo/CoreVideo.h>
#include <IOSurface/IOSurface.h>
#include <algorithm>

// Core ML takes a network as a protobuf message (Model.proto and MIL.proto of
// coremltools). The one needed here is small enough to write by hand.
namespace {

/// A protobuf message under construction.
struct Msg {
    std::string b;
    void varint(uint64_t v) {
        for (; v > 127; v >>= 7) b += (char)(v | 128);
        b += (char)v;
    }
    Msg& num(int field, uint64_t v) { varint(field << 3); varint(v); return *this; }
    Msg& str(int field, const std::string& s) { varint(field << 3 | 2); varint(s.size()); b += s; return *this; }
    Msg& sub(int field, const Msg& m) { return str(field, m.b); }
    /// An entry of a map<string, message>.
    Msg& entry(int field, const std::string& key, const Msg& m) { return sub(field, Msg().str(1, key).sub(2, m)); }
};

enum { kString = 2, kFloat16 = 10, kInt32 = 23 };   // MIL data types

Msg tensorType(int type, const std::vector<int>& dims) {
    Msg t;
    t.num(1, type).num(2, dims.size());
    for (int d : dims) t.sub(3, Msg().sub(1, Msg().num(1, d)));
    return Msg().sub(1, t);
}

Msg valueType(int channels) { return tensorType(kFloat16, {1, channels, 1, kAneTokens}); }

Msg named(const std::string& name, const Msg& type) { return Msg().str(1, name).sub(2, type); }

// Arguments of an operation: another value, or a constant.
Msg value(const std::string& name) { return Msg().sub(1, Msg().str(1, name)); }
Msg constant(const Msg& value) { return Msg().sub(1, Msg().sub(2, value)); }
Msg text(const std::string& s) { return Msg().sub(2, tensorType(kString, {})).sub(3, Msg().sub(1, Msg().sub(4, Msg().str(1, s)))); }
Msg ints(const std::vector<int>& v) {   // one number: a scalar
    Msg packed;
    for (int x : v) packed.varint(x);
    return Msg().sub(2, tensorType(kInt32, v.size() == 1 ? std::vector<int>{} : std::vector<int>{(int)v.size()}))
                .sub(3, Msg().sub(1, Msg().sub(2, Msg().str(1, packed.b))));
}

const char* kBlob = "weights.bin";
Msg stored(const std::vector<int>& dims, size_t offset) {
    return Msg().sub(2, tensorType(kFloat16, dims)).sub(5, Msg().str(1, kBlob).num(2, offset));
}

/// An operation with its results.
std::string operation(const std::string& type, const std::vector<std::pair<std::string, Msg>>& in, const std::vector<std::pair<std::string, Msg>>& out) {
    Msg o;
    o.str(1, type);
    for (auto& i : in) o.entry(2, i.first, i.second);
    for (auto& r : out) o.sub(3, named(r.first, r.second));
    return Msg().sub(3, o.entry(5, "name", text(out[0].first))).b;
}

} // namespace

AneBuf AneBuf::make(int channels) {
    CVPixelBufferRef pixels = nil;
    NSDictionary* options = @{(id)kCVPixelBufferIOSurfacePropertiesKey: @{}};
    CVPixelBufferCreate(nil, kAneTokens, channels, kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef)options, &pixels);
    check(pixels != nil, "cannot allocate memory for the Neural Engine");
    IOSurfaceRef surface = CVPixelBufferGetIOSurface(pixels);
    check(surface && IOSurfaceGetBytesPerRow(surface) == kAneTokens * 2, "row size of a Neural Engine buffer");
    AneBuf b;
    b.array = [[MLMultiArray alloc] initWithPixelBuffer:pixels shape:@[@1, @(channels), @1, @(kAneTokens)]];   // keeps the memory alive
    b.gpu = Metal::get().wrap(IOSurfaceGetBaseAddress(surface), IOSurfaceGetAllocSize(surface));
    CVPixelBufferRelease(pixels);
    return b;
}

AneProgram::Value AneProgram::input(int channels) {
    inputs.push_back({"x" + std::to_string(inputs.size()), channels});
    return inputs.back();
}

void AneProgram::output(const Value& v) { outputs.push_back(v); }

AneProgram::Value AneProgram::op(const char* type, int channels, const std::vector<std::pair<std::string, std::string>>& in) {
    const Value v{"v" + std::to_string(count++), channels};
    std::vector<std::pair<std::string, Msg>> args;
    for (auto& i : in) args.push_back({i.first, value(i.second)});
    operations += operation(type, args, {{v.name, valueType(channels)}});
    return v;
}

/// Room for a tensor in the weight file: a 64-byte header, then for each tensor
/// 64 bytes about it and its data.
__fp16* AneProgram::tensor(size_t count, size_t& offset) {
    const size_t bytes = count * sizeof(__fp16);
    if (!blob) {
        blob = [NSMutableData dataWithLength:64];
        ((uint32_t*)blob.mutableBytes)[1] = 2;   // version
    }
    offset = blob.length;
    [blob increaseLengthBy:64 + (bytes + 63) / 64 * 64];
    uint8_t* b = (uint8_t*)blob.mutableBytes;
    ((uint32_t*)b)[0]++;
    uint8_t* h = b + offset;
    ((uint32_t*)h)[0] = 0xdeadbeef;
    ((uint32_t*)h)[1] = 1;   // fp16
    ((uint64_t*)h)[1] = bytes;
    ((uint64_t*)h)[2] = offset + 64;
    return (__fp16*)(h + 64);
}

AneProgram::Value AneProgram::matrix(const Value& x, int rows, const Rows& w) {
    const size_t n = x.channels;
    size_t at;
    __fp16* out = tensor(rows * n, at);
    constexpr int kBlock = 64;
    dispatch_apply((rows + kBlock - 1) / kBlock, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t block) {
        std::vector<float> row(n);
        const int first = (int)block * kBlock;
        for (int r = first; r < std::min(rows, first + kBlock); r++) {
            w(r, row.data());
            std::copy(row.begin(), row.end(), out + r * n);
        }
    });
    const Value v{"v" + std::to_string(count++), rows};
    operations += operation("conv", {{"x", value(x.name)}, {"weight", constant(stored({rows, (int)n, 1, 1}, at))}, {"strides", constant(ints({1, 1}))},
                                     {"dilations", constant(ints({1, 1}))}, {"pad_type", constant(text("valid"))}, {"pad", constant(ints({0, 0, 0, 0}))},
                                     {"groups", constant(ints({1}))}}, {{v.name, valueType(rows)}});
    return v;
}

AneProgram::Value AneProgram::scale(const Value& x, const std::vector<float>& factors) {
    size_t at;
    std::copy(factors.begin(), factors.end(), tensor(factors.size(), at));
    const Value v{"v" + std::to_string(count++), x.channels};
    operations += operation("mul", {{"x", value(x.name)}, {"y", constant(stored({1, (int)factors.size(), 1, 1}, at))}}, {{v.name, valueType(x.channels)}});
    return v;
}

std::vector<AneProgram::Value> AneProgram::split(const Value& x, const std::vector<int>& sizes) {
    std::vector<Value> parts;
    std::vector<std::pair<std::string, Msg>> out;
    for (int n : sizes) {
        parts.push_back({"v" + std::to_string(count++), n});
        out.push_back({parts.back().name, valueType(n)});
    }
    operations += operation("split", {{"x", value(x.name)}, {"split_sizes", constant(ints(sizes))}, {"axis", constant(ints({1}))}}, out);
    return parts;
}

bool AneProgram::load() {
    // Core ML logs hundreds of lines for a network that comes from memory.
    setenv("CFLOG_FORCE_DISABLE_STDERR", "1", 1);
    Msg function, description, block;
    auto feature = [](const Value& v) {
        Msg shape;
        for (int d : {1, v.channels, 1, kAneTokens}) shape.varint(d);
        return Msg().str(1, v.name).sub(3, Msg().sub(5, Msg().str(1, shape.b).num(2, 65552)));   // 65552: FLOAT16
    };
    for (const Value& v : inputs) {
        description.sub(1, feature(v));
        function.sub(1, named(v.name, valueType(v.channels)));
    }
    for (const Value& v : outputs) {
        description.sub(10, feature(v));
        block.str(2, v.name);
    }
    block.b += operations;
    function.str(2, "CoreML8").entry(3, "CoreML8", block);
    const std::string spec = Msg().num(1, 9).sub(2, description).sub(502, Msg().num(1, 1).entry(2, "main", function)).b;

    NSError* why = nil;
    MLModelAsset* asset = [MLModelAsset modelAssetWithSpecificationData:[NSData dataWithBytes:spec.data() length:spec.size()]
                                                            blobMapping:@{[NSURL URLWithString:@(kBlob)]: blob} error:&why];
    blob = nil;
    operations.clear();
    __block NSError* err = why;
    __block MLModel* loaded = nil;
    if (asset) {
        MLModelConfiguration* config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [MLModel loadModelAsset:asset configuration:config completionHandler:^(MLModel* m, NSError* e) {
            loaded = m;
            err = e;
            dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    }
    model = loaded;
    if (!model) fprintf(stderr, "[ane] %s\n", err ? err.description.UTF8String : "cannot load");
    return model != nil;
}

bool AneProgram::run(const std::vector<AneBuf>& in, const std::vector<AneBuf>& out) const {
    @autoreleasepool {
        NSMutableDictionary *from = [NSMutableDictionary dictionary], *to = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < inputs.size(); i++) from[@(inputs[i].name.c_str())] = in[i].array;
        for (size_t i = 0; i < outputs.size(); i++) to[@(outputs[i].name.c_str())] = out[i].array;
        MLPredictionOptions* options = [MLPredictionOptions new];
        options.outputBackings = to;
        NSError* err = nil;
        id<MLFeatureProvider> got = [model predictionFromFeatures:[[MLDictionaryFeatureProvider alloc] initWithDictionary:from error:&err]
                                                          options:options error:&err];
        bool ok = got != nil;
        for (NSString* name in to) ok = ok && [got featureValueForName:name].multiArrayValue == to[name];
        if (!ok) fprintf(stderr, "[ane] %s\n", err ? err.description.UTF8String : "the output went elsewhere");
        return ok;
    }
}

AneQueue::AneQueue() {
    ready = [Metal::get().dev newSharedEvent];
    check(ready != nil, "shared event");
    worker = std::thread([this] { loop(); });
}

AneQueue::~AneQueue() {
    {
        std::lock_guard<std::mutex> lock(mu);
        stop = true;
    }
    cv.notify_one();
    worker.join();
}

uint64_t AneQueue::push(Job job) {
    {
        std::lock_guard<std::mutex> lock(mu);
        jobs.push_back(std::move(job));
    }
    cv.notify_one();
    return ++count;
}

void AneQueue::commitAfter(uint64_t job, id<MTLCommandBuffer> cb) {
    {
        std::lock_guard<std::mutex> lock(mu);
        if (ended < job) {
            held.push_back({job, cb});
            return;
        }
    }
    [cb commit];
}

void AneQueue::loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint64_t n = 1;; n++) @autoreleasepool {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return stop || !jobs.empty(); });
            if (jobs.empty()) return;
            job = std::move(jobs.front());
            jobs.pop_front();
        }
        // After an error on the GPU the signal never comes.
        while (!stop && !broken && ready.signaledValue < n)
            if (![ready waitUntilSignaledValue:n timeoutMS:100] && job.source.status >= MTLCommandBufferStatusCompleted && ready.signaledValue < n) broken = true;
        for (size_t i = 0; i < job.in.size() && !stop && !broken; i++)
            if (!job.program->run(job.in[i], job.out[i])) broken = true;
        std::vector<id<MTLCommandBuffer>> go;
        {
            std::lock_guard<std::mutex> lock(mu);
            ended = n;
            for (auto& h : held) if (h.first <= n) go.push_back(h.second);
            std::erase_if(held, [&](auto& h) { return h.first <= n; });
        }
        for (id<MTLCommandBuffer> cb : go) [cb commit];
    }
}
