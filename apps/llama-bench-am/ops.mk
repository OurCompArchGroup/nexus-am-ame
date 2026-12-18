OPS_OBJS := $(addprefix $(OUT)/,ops.o ggml-cpu-single.o ggml-ops.o binary-ops.o)

$(OUT)/ops.o: $(CURDIR)/ops.cpp
$(OUT)/ggml-ops.o: $(CPU)/ops.cpp
$(OUT)/binary-ops.o: $(CPU)/binary-ops.cpp

$(filter-out $(OUT)/ggml-cpu-single.o,$(OPS_OBJS)): | $(OUT)
	$(CXX) $(KCFLAGS) -std=c++17 -fno-exceptions -fno-rtti -c $< -o $@

# Compile the production CPU implementation in C so its private
# ggml_threadpool definition and MUL_MAT entry point stay in their native TU.
$(OUT)/ggml-cpu-single.o: $(CURDIR)/ops.cpp $(CPU)/ggml-cpu.c | $(OUT)
	$(CC) $(KCFLAGS) -x c -std=gnu11 -DAM_GGML_CPU_C_TU -c $< -o $@
