LLAMA = /home/ubuntu/hymt-bench/llama.cpp
CPPFLAGS = -I$(LLAMA)/ggml/include -I$(LLAMA)/vendor
CXXFLAGS = -std=c++17 -O2 -fopenmp -Wall -Wextra
LDFLAGS = -L/tmp/ggmlbuild/ggml/src
LDLIBS = -lggml -lggml-cpu -lggml-base -lpthread -lm
export TMPDIR := $(CURDIR)

.PHONY: all check
all: flow_patch assimilate step
flow_patch: flow_patch.hpp
assimilate: assimilate.hpp
step: flow_patch.hpp assimilate.hpp vocoder.hpp
flow_patch assimilate step: %: %.cpp caramel.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

check: all
	./flow_patch
	./assimilate
	./step
