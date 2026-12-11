SP ?= ../.venv/lib/python3.12/site-packages/nvidia
CUDA_INC ?= -I$(SP)/cuda_runtime/include -I$(SP)/cuda_nvcc/include
CUDART ?= $(SP)/cuda_runtime/lib/libcudart.so.12
CUBLAS_LIB ?= $(SP)/cublas/lib
PYTHON ?= ../.venv/bin/python
SRCS = device.c runtime.c driver.c nvml.c memory.c launch.c stream.c stubs.c runtime_stubs.c \
       darkapi.c procaddr.c events.c nolog.c
TESTS = tests/test_darkapi tests/test_sgemm tests/test_nolog

all: libfakecuda.so lib/libnvidia-ml.so.1 plugins

libfakecuda.so: $(SRCS) fakecuda.h events.h libcudart.map
	gcc -O2 -Wall -shared -fPIC $(CUDA_INC) -Wl,--version-script=libcudart.map,-soname,libcuda.so.1 -o $@ $(SRCS) -lpthread -ldl

runtime_stubs.c: tools/gen_runtime_stubs.sh
	sh tools/gen_runtime_stubs.sh $(CUDART) > $@

plugins: plugins/libexample_counter.so

plugins/libexample_counter.so: plugins/example_counter.c events.h
	gcc -O2 -Wall -shared -fPIC -o $@ $< -lpthread

lib/libnvidia-ml.so.1:
	mkdir -p lib
	ln -sf ../libfakecuda.so $@

tests/test_darkapi: tests/test_darkapi.c
	gcc -O2 -Wall -o $@ $< -ldl

tests/test_nolog: tests/test_nolog.c
	gcc -O2 -Wall -o $@ $<

tests/test_sgemm: tests/test_sgemm.c
	gcc -O2 -Wall $(CUDA_INC) -o $@ $< $(CUBLAS_LIB)/libcublas.so.12 $(CUDART) \
	  -Wl,-rpath,$(abspath $(CUBLAS_LIB)):$(abspath $(dir $(CUDART)))

test: all $(TESTS)
	./run ./tests/test_darkapi
	./run ./tests/test_sgemm
	FAKECUDA_NOLOG='*.log' ./run ./tests/test_nolog
	./run $(PYTHON) tests/test_matmul.py
	./run $(PYTHON) demo.py

clean:
	rm -rf *.so plugins/*.so lib $(TESTS) runtime_stubs.c

.PHONY: all plugins test clean
