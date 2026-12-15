#pragma once
#include "base/common.h"

/// A file mapped read-only into memory.
struct FileMap {
    void* base = nullptr;
    size_t len = 0;
    int fd = -1;

    explicit FileMap(const std::string& path);
    ~FileMap();
    FileMap(const FileMap&) = delete;
    FileMap& operator=(const FileMap&) = delete;
};

std::string readFile(const std::string& path);
