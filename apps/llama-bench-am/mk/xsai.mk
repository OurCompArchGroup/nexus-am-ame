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
WRAPS := --wrap=ggml_abort --defsym=xsai_heap=1 --wrap=xsai_aligned_alloc \
         --wrap=ggml_fp32_to_fp16_row --wrap=main
ifeq ($(FIRMWARE),1)
WRAPS += --defsym=xsai_firmware=1
endif
XSAI_CORE_OBJS := $(addprefix $(OUT)/,schedule.o ggml-backend.o ggml-threading.o ggml-xsai.o matmul.o xsai-ops.o)
XSAI_EXTRA_OBJS := $(addprefix $(OUT)/,attention.o attention-schedule.o divsplit-encode.o \
    divsplit-normalize.o projection-shared.o rowpeak.o kv-mode.o causal-mode.o flash-mode.o down-overlap.o)
XSAI_OBJS := $(XSAI_CORE_OBJS) $(XSAI_EXTRA_OBJS)
EXTRA_OBJS := $(addprefix $(OUT)/,boot.o ggml_fp16.o)
GUEST_LIBS := $(OUT)/kernels.o $(EXTRA_OBJS) $(PROVIDER)/xsai-blas.a \
    $(shell $(RISCV)/bin/riscv64-unknown-linux-gnu-g++ -print-file-name=libstdc++.a)

$(OUT)/kernels.o: $(BASE_OBJS) $(OPS_OBJS) $(XSAI_OBJS) $(OUT)/ggml-alloc.o
	$(LD) -melf64lriscv -r --gc-sections -u am_init -u am_schedule -u am_execute -u am_release \
	    -u ggml_nbytes -u __wrap_xsai_aligned_alloc -u kv_report -u down_overlap \
	    -u _ZNK4xsai6kernel3ame9DownPanel7produceElllPf \
	    -u _ZN4xsai3ops16select_attentionERKNS0_4CallERNS0_5RouteE \
	    -u _ZN4xsai6kernel9attention10flash_pairERKNS1_12FloatingDataItEEPv \
	    $(if $(filter kernel,$(SCOPE)),-u am_kernel) \
	    $(if $(filter dense,$(FIXTURE)),-u am_compare) --wrap=ggml_abort -o $@ $^

$(OUT)/schedule.o: src/schedule.cpp
$(OUT)/schedule.o: KCFLAGS += -DAM_KV_XSAI=$(if $(filter xsai,$(KV)),1,0)
$(OUT)/schedule.o: KCFLAGS += -DAM_WEIGHT_FORMAT=$(if $(filter group,$(WEIGHTS)),0,$(if $(filter channel,$(WEIGHTS)),1,2)) '-DAM_WEIGHT_NAME="$(WEIGHTS)"' -DAM_EXPOSE_GLU=$(EXPOSE_GLU)
$(OUT)/ggml-backend.o: $(GGML)/src/ggml-backend.cpp
$(OUT)/ggml-threading.o: $(GGML)/src/ggml-threading.cpp
$(OUT)/ggml-xsai.o: $(XSAI)/ggml-xsai.cpp
$(OUT)/matmul.o: $(XSAI)/matmul.cpp
$(OUT)/xsai-ops.o: $(XSAI)/ops.cpp
$(OUT)/attention.o: $(XSAI)/attention.cpp
$(OUT)/attention-schedule.o: $(XSAI)/attention_schedule.cpp
$(OUT)/divsplit-encode.o: $(XSAI)/divsplit_encode.cpp
$(OUT)/divsplit-normalize.o: $(XSAI)/divsplit_normalize.cpp
$(OUT)/rowpeak.o: $(XSAI)/rowpeak.cpp
$(OUT)/kv-mode.o: $(XSAI)/kv_mode.cpp
$(OUT)/causal-mode.o: $(XSAI)/causal_mode.cpp
$(OUT)/flash-mode.o: $(XSAI)/flash_mode.cpp
$(OUT)/down-overlap.o: $(XSAI)/down_overlap.cpp
$(OUT)/boot.o: $(XSAI)/kv_boot.cpp
$(OUT)/ggml_fp16.o: $(XSAI)/ggml_fp16.cpp

XSAI_COMMON_FLAGS := -DXSAI_BLAS_HAS_XSAI_KERNELS -I$(XSAI) -I$(BLAS)/include \
    -I$(BLAS)/src -I$(BLAS)/src/kernels -I$(BLAS)/src/kernels/rvv \
    -std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit
XSAI_RVV_FLAGS := -DRUNTIME_AM -DXSAI_BLAS_AME_ROW_BYTES=64 -DXSAI_BLAS_AME_TENSOR_MN_FIXED=0 \
    -DXSAI_BLAS_FAST_SWIGLU -DXSAI_BLAS_HAS_XSAI_KERNELS -I$(XSAI) -I$(BLAS)/include \
    -I$(BLAS)/src -I$(BLAS)/src/kernels -I$(BLAS)/src/kernels/rvv -I$(BLAS)/src/ops \
    -std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit
XSAI_DIVSPLIT_FLAGS := $(XSAI_RVV_FLAGS) -DXSAI_BLAS_ZVFEXP -DXSAI_KERNEL_NAMESPACE=rvv
XSAI_SCHEDULE_FLAGS := -DRUNTIME_AM -DXSAI_AME_WIDTH=128 -DXSAI_KERNEL_NAMESPACE=ame \
    -DXSAI_BLAS_ZVFEXP -I$(XSAI) -I$(BLAS)/include -I$(BLAS)/src/kernels \
    -std=c++20 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit
$(XSAI_CORE_OBJS): | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_COMMON_FLAGS) -c $< -o $@
$(OUT)/attention.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_RVV_FLAGS) -c $< -o $@
$(OUT)/divsplit-encode.o $(OUT)/divsplit-normalize.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_DIVSPLIT_FLAGS) -c $< -o $@
$(OUT)/divsplit-encode.o: KCFLAGS += -mllvm -enable-misched=false
$(OUT)/projection-shared.o: $(XSAI)/projection_shared.cpp
$(OUT)/projection-shared.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_RVV_FLAGS) -fno-vectorize -c $< -o $@
$(OUT)/attention-schedule.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_SCHEDULE_FLAGS) -c $< -o $@
$(OUT)/rowpeak.o $(OUT)/kv-mode.o $(OUT)/causal-mode.o $(OUT)/flash-mode.o $(OUT)/down-overlap.o: | $(OUT)
	$(CXX) $(KCFLAGS) -c $< -o $@
$(OUT)/boot.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_RVV_FLAGS) -ffreestanding -c $< -o $@
$(OUT)/ggml_fp16.o: | $(OUT)
	$(CXX) $(KCFLAGS) $(XSAI_COMMON_FLAGS) -c $< -o $@
$(OUT)/ggml-alloc.o: $(GGML)/src/ggml-alloc.c | $(OUT)
	$(CC) $(KCFLAGS) -std=gnu11 -c $< -o $@

.PHONY: provider-build
$(PROVIDER)/xsai-blas.a: provider-build | $(OUT)
	cmake -S "$(BLAS)" -B "$(PROVIDER)" -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_TOOLCHAIN_FILE="$(abspath $(BLAS))/cmake/riscv64-baremetal.cmake" \
	    -DXSAI_BLAS_LLVM_ROOT="$(LLVM_HOME)" -DXSAI_BLAS_BUILD_TESTS=OFF -DXSAI_BLAS_AME_TENSOR_MN=$(ROWS) \
	    -DXSAI_BLAS_ENABLE_ZVFEXP=ON -DXSAI_BLAS_FAST_SWIGLU=ON
	+cmake --build "$(PROVIDER)" --target xsai-blas
