XSAI := $(GGML)/src/ggml-xsai
ifeq ($(wildcard $(XSAI)/ggml-xsai.cpp),)
$(error Set LLAMA to a llama.cpp checkout with ggml/src/ggml-xsai)
endif
ifeq ($(wildcard $(BLAS)/cmake/riscv64-baremetal.cmake),)
$(error Set BLAS to the native C++20 xsai-blas checkout)
endif
ifeq ($(filter $(ROWS),64 128),)
$(error ROWS must be 64 or 128)
endif
PROVIDER_KEY := $(shell printf '%s\n' '$(abspath $(BLAS))' '$(LLVM_HOME)' '$(RISCV)' '$(ROWS)' | sha256sum | cut -c1-16)
PROVIDER := $(OUT)/provider-$(PROVIDER_KEY)
WRAPS := --wrap=ggml_abort --defsym=xsai_heap=1 --wrap=xsai_aligned_alloc
ifeq ($(FIRMWARE),1)
WRAPS += --defsym=xsai_firmware=1
endif
XSAI_OBJS := $(addprefix $(OUT)/,schedule.o ggml-backend.o ggml-threading.o ggml-xsai.o matmul.o xsai-ops.o)
GUEST_LIBS := $(OUT)/kernels.o $(PROVIDER)/xsai-blas.a \
    $(shell $(RISCV)/bin/riscv64-unknown-linux-gnu-g++ -print-file-name=libstdc++.a)

$(OUT)/kernels.o: $(BASE_OBJS) $(OPS_OBJS) $(XSAI_OBJS) $(OUT)/ggml-alloc.o
	$(LD) -melf64lriscv -r --gc-sections -u am_init -u am_schedule -u am_execute -u am_release \
	    -u ggml_nbytes -u __wrap_xsai_aligned_alloc $(if $(filter kernel,$(SCOPE)),-u am_kernel) \
	    $(if $(filter dense,$(FIXTURE)),-u am_compare) --wrap=ggml_abort -o $@ $^

$(OUT)/schedule.o: src/schedule.cpp
$(OUT)/schedule.o: KCFLAGS += -DAM_KV_XSAI=$(if $(filter xsai,$(KV)),1,0)
$(OUT)/schedule.o: KCFLAGS += -DAM_WEIGHT_FORMAT=$(if $(filter group,$(WEIGHTS)),0,$(if $(filter channel,$(WEIGHTS)),1,2)) '-DAM_WEIGHT_NAME="$(WEIGHTS)"' -DAM_EXPOSE_GLU=$(EXPOSE_GLU)
$(OUT)/ggml-backend.o: $(GGML)/src/ggml-backend.cpp
$(OUT)/ggml-threading.o: $(GGML)/src/ggml-threading.cpp
$(OUT)/ggml-xsai.o: $(XSAI)/ggml-xsai.cpp
$(OUT)/matmul.o: $(XSAI)/matmul.cpp
$(OUT)/xsai-ops.o: $(XSAI)/ops.cpp
$(XSAI_OBJS): | $(OUT)
	$(CXX) $(KCFLAGS) -I$(BLAS)/include -std=c++20 -fno-exceptions -fno-rtti \
	    -fno-threadsafe-statics -fno-use-cxa-atexit -c $< -o $@
$(OUT)/ggml-alloc.o: $(GGML)/src/ggml-alloc.c | $(OUT)
	$(CC) $(KCFLAGS) -std=gnu11 -c $< -o $@

.PHONY: provider-build
$(PROVIDER)/xsai-blas.a: provider-build | $(OUT)
	cmake -S "$(BLAS)" -B "$(PROVIDER)" -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_TOOLCHAIN_FILE="$(abspath $(BLAS))/cmake/riscv64-baremetal.cmake" \
	    -DXSAI_BLAS_LLVM_ROOT="$(LLVM_HOME)" -DXSAI_BLAS_BUILD_TESTS=OFF -DXSAI_BLAS_AME_TENSOR_MN=$(ROWS)
	+cmake --build "$(PROVIDER)" --target xsai-blas
