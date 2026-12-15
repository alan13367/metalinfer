#include "base/file.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

FileMap::FileMap(const std::string& path) {
    fd = open(path.c_str(), O_RDONLY);
    check(fd >= 0, "cannot open " + path);
    struct stat st {};
    check(fstat(fd, &st) == 0, "cannot read the size of " + path);
    len = (size_t)st.st_size;
    if (!len) return;   // mmap rejects empty files
    base = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) base = nullptr;
    check(base != nullptr, "cannot map " + path);
}

FileMap::~FileMap() {
    if (base) munmap(base, len);
    if (fd >= 0) close(fd);
}

std::string readFile(const std::string& path) {
    FileMap m(path);
    return m.len ? std::string((const char*)m.base, m.len) : std::string();
}
