#pragma once
#include "gpu/metal.h"
#include <CoreML/CoreML.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

/// Tokens per run of a matrix on the Neural Engine. Its programs have fixed
/// shapes, and this is the fastest one for the large matrices.
constexpr int kAneTokens = 256;

/// fp16 memory that the GPU and the Neural Engine share: `channels` rows of
/// kAneTokens values, so transposed compared to the GPU's buffers.
struct AneBuf {
    MBuf gpu;
    MLMultiArray* array = nil;
    static AneBuf make(int channels);
};

/// A small network for the Neural Engine, compiled by Core ML. It is built one
/// operation at a time; every value has some channels for each of kAneTokens
/// tokens.
class AneProgram {
public:
    struct Value { std::string name; int channels; };
    /// Writes one row of a matrix.
    typedef std::function<void(int row, float* out)> Rows;
    /// Columns per matrix: wider ones are about twice as fast in pieces.
    static constexpr int kPiece = 2048;

    Value input(int channels);
    void output(const Value& v);
    Value matrix(const Value& x, int rows, const Rows& w);
    /// x times one factor, or one per channel.
    Value scale(const Value& x, const std::vector<float>& factors);
    Value add(const Value& a, const Value& b) { return op("add", a.channels, {{"x", a.name}, {"y", b.name}}); }
    Value mul(const Value& a, const Value& b) { return op("mul", a.channels, {{"x", a.name}, {"y", b.name}}); }
    Value div(const Value& a, const Value& b) { return op("real_div", a.channels, {{"x", a.name}, {"y", b.name}}); }
    Value sqrt(const Value& x) { return op("sqrt", x.channels, {{"x", x.name}}); }
    Value sigmoid(const Value& x) { return op("sigmoid", x.channels, {{"x", x.name}}); }
    /// Not the built-in one, which is off by up to 0.015.
    Value silu(const Value& x) { return mul(x, sigmoid(x)); }
    /// Cuts x into values of so many channels.
    std::vector<Value> split(const Value& x, const std::vector<int>& sizes);

    /// Compiles it; it needs at least one matrix or scale. False if that failed.
    bool load();
    /// Buffers in the order of the input() and output() calls. False if it failed.
    bool run(const std::vector<AneBuf>& in, const std::vector<AneBuf>& out) const;

private:
    int count = 0;
    std::vector<Value> inputs, outputs;
    std::string operations;       // encoded
    NSMutableData* blob = nil;    // weight file
    MLModel* model = nil;
    Value op(const char* type, int channels, const std::vector<std::pair<std::string, std::string>>& in);
    __fp16* tensor(size_t count, size_t& offset);
};

/// Runs programs in the order they were queued, each once the GPU has signalled
/// that its input is there, and submits the GPU's work that needs the output.
///
/// The GPU itself never waits: macOS aborts a command buffer that waits for an
/// event for more than 5 seconds, which a stall or a suspended process can cause.
class AneQueue {
public:
    AneQueue();
    /// Skips the jobs that have not started, and submits what waits for them.
    ~AneQueue();
    struct Job {
        const AneProgram* program;
        std::vector<std::vector<AneBuf>> in, out;   // per run
        id<MTLCommandBuffer> source;                // sets `ready` to the job's number
    };
    /// Returns the job's number, which is one more than the last one's.
    uint64_t push(Job job);
    id<MTLSharedEvent> ready = nil;
    /// Commits `cb` as soon as a job has ended, also if it failed.
    void commitAfter(uint64_t job, id<MTLCommandBuffer> cb);
    /// Whether a job has failed since the start. Its output is garbage then, and
    /// the ones after it are skipped.
    bool failed() const { return broken; }

private:
    uint64_t count = 0;
    std::mutex mu;   // of the next four
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::vector<std::pair<uint64_t, id<MTLCommandBuffer>>> held;
    uint64_t ended = 0;
    std::atomic<bool> stop{false}, broken{false};
    std::thread worker;
    void loop();
};
