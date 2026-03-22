CMAKE ?= cmake
BUILD_DIR ?= build
CMAKE_ARGS ?=
CUDA_ARCH ?= 80

.PHONY: all configure build clean test demo

all: build

configure:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH) $(CMAKE_ARGS)

build: configure
	$(CMAKE) --build $(BUILD_DIR) -j

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

demo: build
	./$(BUILD_DIR)/minimal_decode_demo --help

clean:
	rm -rf $(BUILD_DIR)
