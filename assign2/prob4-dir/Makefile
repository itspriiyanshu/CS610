CC=gcc
CXX=g++

# Preprocessing flags, not C++ flags
CPPFLAGS=

# Reduce noise in the generated assembly for ease of reading
CFLAGS=-std=c17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fcf-protection=none

CXXFLAGS=-std=c++17 -masm=att -msse4 -mavx2 -march=native -fopenmp -fverbose-asm -fno-asynchronous-unwind-tables -fno-exceptions -fno-rtti -fcf-protection=none

DEFS=
LIBS=-pthread

.DEFAULT_TARGET: all
# First target is the default target
all: problem4-v0 problem4 problem4_2 problem4_3

problem4-v0: problem4-v0.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -O3 $< -o $(patsubst %.c,%.out,$<)

problem4: problem4.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $< -o $(patsubst %.cpp,%.out,$<)
problem4_2: problem4_2.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $< -o $(patsubst %.cpp,%.out,$<)
problem4_3: problem4_3.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 $< -o $(patsubst %.cpp,%.out,$<)
# The target is not a filename, always run the rule even if there is a file
# called "clean".
.PHONY: clean
clean:
	rm -f -- *.out *.s *.vect compile_commands.json output*
