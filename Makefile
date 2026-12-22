CXX := clang++
CXXFLAGS := -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Isrc -MMD -MP
OBJCFLAGS := -fobjc-arc -Wno-deprecated-declarations
LDLIBS := -framework Metal -framework Foundation -framework CoreML -framework CoreVideo -framework IOSurface -framework CoreGraphics -framework ImageIO
BUILD := build
PREFIX ?= $(HOME)/.local

# Compiled as one unit, in this order: common.metal has what the others share.
KERNELS := $(addprefix kernels/,common.metal matvec.metal matmul.metal hyper_connection.metal \
             linear_attention.metal attention.metal moe.metal ple.metal mtp.metal ane.metal vision.metal \
             dense.metal dflash.metal glimmer.metal glimmer_vision.metal)

SRCS := $(wildcard src/*/*.cpp src/*/*.mm)
OBJS := $(patsubst src/%,$(BUILD)/%.o,$(SRCS)) $(BUILD)/kernels.o
UNIT_TESTS := $(patsubst tests/unit/%.cpp,$(BUILD)/tests/%,$(wildcard tests/unit/*.cpp)) \
              $(patsubst tests/unit/%.mm,$(BUILD)/tests/%,$(wildcard tests/unit/*.mm))
MODEL_TESTS := $(patsubst tests/model/%.mm,$(BUILD)/tests/%,$(wildcard tests/model/*.mm))

all: metalinfer

metalinfer: $(OBJS) $(BUILD)/main.cpp.o
	$(CXX) $^ -o $@ $(LDLIBS)

$(BUILD)/%.cpp.o: src/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.mm.o: src/%.mm
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -c $< -o $@

# The kernel sources are embedded in the binary and compiled when it starts.
# #line keeps file names and line numbers in compiler messages right.
$(BUILD)/kernels.metal: $(KERNELS) Makefile
	@mkdir -p $(@D)
	@for f in $(KERNELS); do echo "#line 1 \"$$f\""; cat $$f; done > $@

$(BUILD)/kernels.cpp: $(BUILD)/kernels.metal
	@cd $(BUILD) && xxd -i kernels.metal > kernels.cpp

$(BUILD)/kernels.o: $(BUILD)/kernels.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Quick tests that need neither the model nor the GPU.
test: $(UNIT_TESTS)
	@for t in $^; do $$t || exit 1; done

# Tests against the real model; see tests/model/README.md.
model-tests: $(MODEL_TESTS)

$(BUILD)/tests/%: tests/unit/%.cpp $(OBJS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -Itests $< $(OBJS) -o $@ $(LDLIBS)

$(BUILD)/tests/%: tests/unit/%.mm $(OBJS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -Itests $< $(OBJS) -o $@ $(LDLIBS)

$(BUILD)/tests/%: tests/model/%.mm $(OBJS)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(OBJCFLAGS) -Itests $< $(OBJS) -o $@ $(LDLIBS)

# The binary needs nothing else: the kernels are inside. It is replaced, not
# overwritten, because a running one may be in use by the service.
install: metalinfer
	@mkdir -p "$(PREFIX)/bin"
	@cp -f metalinfer "$(PREFIX)/bin/.metalinfer.new" && mv -f "$(PREFIX)/bin/.metalinfer.new" "$(PREFIX)/bin/metalinfer"
	@echo "installed $(PREFIX)/bin/metalinfer"
	@case ":$$PATH:" in *":$(PREFIX)/bin:"*) ;; *) echo "add $(PREFIX)/bin to your PATH to run it by name";; esac
	@"$(PREFIX)/bin/metalinfer" models || true

uninstall:
	-@"$(PREFIX)/bin/metalinfer" service stop
	rm -f "$(PREFIX)/bin/metalinfer"

clean:
	rm -rf $(BUILD) metalinfer

-include $(shell find $(BUILD) -name '*.d' 2>/dev/null)

.PHONY: all test model-tests install uninstall clean
