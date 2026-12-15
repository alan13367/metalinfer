#pragma once
#include <string>
#include <utility>
#include <vector>

/// Cuts streamed text at the first stop string. Text that may be the start of
/// one is held back.
class StopFilter {
public:
    StopFilter() = default;
    explicit StopFilter(std::vector<std::string> stopStrings) : stops(std::move(stopStrings)) { std::erase(stops, ""); }

    /// Returns the text that is safe to pass on.
    std::string push(const std::string& text) {
        if (stops.empty()) return text;
        if (hit_) return "";
        held += text;
        size_t at = std::string::npos, keep = 0;
        for (auto& s : stops) at = std::min(at, held.find(s));
        if (at != std::string::npos) {
            hit_ = true;
            return held.substr(0, at);
        }
        for (auto& s : stops)
            for (size_t k = std::min(held.size(), s.size() - 1); k > keep; k--)
                if (held.compare(held.size() - k, k, s, 0, k) == 0) keep = k;
        std::string out = held.substr(0, held.size() - keep);
        held.erase(0, held.size() - keep);
        return out;
    }
    /// The text is over: what was still held back.
    std::string finish() { return hit_ ? "" : std::exchange(held, ""); }
    bool hit() const { return hit_; }

private:
    std::vector<std::string> stops;
    std::string held;
    bool hit_ = false;
};
