CC=gcc
CXX=g++
NVCC=nvcc
CFLAGS=-O3 -std=c17
CXXFLAGS=-O3 -std=c++17
CPPFLAGS=
CUDAFLAGS=-O3 -std=c++17 -arch=sm_86 -lineinfo -res-usage -src-in-ptx

P1_PARTS=cte-basic uvm-basic cte-opt uvm-opt

# First target is the default target
all: problem1-all problem2 gen-traces

# Builds the combined driver and one binary per part of problem 1
problem1-all: problem1 $(P1_PARTS)

# $@ is a variable that contains the target name.
problem1: problem1.cu cte-basic.cu uvm-basic.cu cte-opt.cu uvm-opt.cu prefix-sum.cuh
	$(NVCC) $(CUDAFLAGS) $< -o $@.out

$(P1_PARTS): %: %.cu prefix-sum.cuh
	$(NVCC) $(CUDAFLAGS) $< -o $@.out

problem2: problem2.cu
	$(NVCC) $(CUDAFLAGS) $< -o $(patsubst %.cu,%.out,$<)

gen-traces: gen-traces.cpp
	$(CXX) $(CXXFLAGS) $< -o $@.out

traces: gen-traces
	mkdir -p traces
	./gen-traces.out 1000 1000 0.5 traces/small 1
	./gen-traces.out 10000 10000 0.5 traces/medium 2
	./gen-traces.out 100000 100000 0.5 traces/large 3
	./gen-traces.out 100000 100000 1.0 traces/allhit 4

.PHONY: all problem1-all problem1 $(P1_PARTS) problem2 gen-traces traces clean

# The target is not a filename
clean:
	rm -f *.out compile_commands.json
