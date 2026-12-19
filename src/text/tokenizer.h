#pragma once
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// Byte-level BPE tokenizer whose merge priority is the token id.
class Tokenizer {
public:
    /// Reads tiktoken.model and tokenizer_config.json, or else tokenizer.json. The
    /// two formats also split text into words differently.
    void load(const std::string& dir);

    /// Appends the tokens of `text`. Control tokens spelled out in the text are
    /// encoded as ordinary characters.
    void encodePlain(const std::string& text, std::vector<int>& out) const;
    /// With allowSpecial, control tokens in the text become their own ids.
    std::vector<int> encode(const std::string& text, bool allowSpecial = false) const;

    /// Id of a control token, -1 if there is none of that name.
    int specialId(const std::string& name) const;
    /// The bytes a token stands for; empty for unknown ids.
    const std::string& bytes(int id) const;

private:
    bool cased = false;                 // words also end where lower case turns into upper case
    struct Hash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const { return std::hash<std::string_view>{}(s); }
    };
    typedef std::unordered_map<std::string, int, Hash, std::equal_to<>> Vocabulary;

    std::vector<std::string> idBytes;   // id -> token bytes
    Vocabulary ranks;                   // token bytes -> id, which is also the merge priority
    Vocabulary specials;                // control token -> id

    void loadTiktoken(const std::string& dir);
    void loadHuggingFace(const std::string& dir);
    void bpe(std::string_view word, std::vector<int>& out) const;
};

/// Turns a stream of tokens into text. An incomplete UTF-8 character at the end
/// is held back until its other bytes arrive.
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer& t) : tokenizer(t) {}
    std::string push(int id);
    /// Ends the stream; an incomplete character is dropped.
    std::string flush() { return drain(true); }

private:
    const Tokenizer& tokenizer;
    std::string pending;
    std::string drain(bool final);
};
