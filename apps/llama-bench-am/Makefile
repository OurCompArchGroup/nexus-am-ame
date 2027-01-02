# Single-hart AM port. Keep the platform and GGML builds private to this app:
# GGML needs hosted declarations and builtin memcpy, AM needs klib headers.
.DEFAULT_GOAL := image
.DELETE_ON_ERROR:
AM_HOME ?= $(abspath ../..)
ROOT := $(abspath $(AM_HOME)/..)
LLVM_HOME ?= $(ROOT)/local/llvm
RISCV_FROM_ENV := $(patsubst %/sysroot,%,$(RISCV_SYSROOT))
ifneq ($(strip $(RISCV_FROM_ENV)),)
RISCV ?= $(RISCV_FROM_ENV)
endif
ifeq ($(strip $(RISCV)),)
ifneq ($(filter clean help,$(MAKECMDGOALS)),)
else
$(error Set RISCV to the RISC-V toolchain prefix or source the repository environment)
endif
endif
SYSROOT ?= $(RISCV)/sysroot
LLAMA ?= $(ROOT)/software/llama.cpp
WRAPPER := $(ROOT)/firmware/riscv-rootfs/apps/llama.cpp
MODEL ?= $(or $(wildcard $(WRAPPER)/models/qwen3_0.6b_q8.gguf.om),$(WRAPPER)/models/Qwen3-0.6B-q8_0.gguf)
BACKEND ?= xsai
ifneq ($(BACKEND),xsai)
$(error llama-bench-am requires ggml-xsai)
endif
PP ?= 256
TG ?= $(if $(filter 128,$(PP)),1,0)
HOST_CXX ?= c++
WEIGHTS ?= channel
EXPOSE_GLU ?= 0
KV ?= xsai
SCOPE ?= model
FIXTURE ?= zero
WORKSPACE ?= 0
FUSED_Q8 ?= 1
ifeq ($(filter $(SCOPE),kernel op layer model),)
$(error SCOPE must be kernel, op, layer or model)
endif
ifeq ($(filter $(FIXTURE),zero dense),)
$(error FIXTURE must be zero or dense)
endif
ifeq ($(filter $(FUSED_Q8),0 1),)
$(error FUSED_Q8 must be 0 or 1)
endif
ifneq ($(FIXTURE)-$(SCOPE),zero-layer)
ifneq ($(PP)-$(TG),256-0)
$(error Extended replay requires PP=256 TG=0)
endif
endif
ifeq ($(FIXTURE),dense)
ifeq ($(filter $(SCOPE)-$(WEIGHTS),layer-group layer-channel layer-tensor kernel-channel),)
$(error Dense replay requires SCOPE=layer or SCOPE=kernel WEIGHTS=channel)
endif
endif
ifneq ($(WORKSPACE),0)
ifneq ($(SCOPE),kernel)
$(error Set SCOPE=kernel to benchmark bounded workspace)
endif
endif
ifeq ($(filter $(KV),cpu xsai),)
$(error KV must be cpu or xsai)
endif
ifeq ($(filter $(EXPOSE_GLU),0 1),)
$(error EXPOSE_GLU must be 0 or 1)
endif
ifeq ($(filter $(WEIGHTS),group channel tensor),)
$(error WEIGHTS must be group, channel or tensor)
endif
BLAS ?= $(ROOT)/software/xsai-blas
DEFAULT_HOST := $(CURDIR)/build/host-xsai-$(shell printf '%s\n' '$(abspath $(LLAMA))' '$(HOST_CXX)' | sha256sum | cut -c1-16)
HOST_BUILD ?= $(DEFAULT_HOST)
MODEL_SRC ?= $(ROOT)/tools/xsai-perf-sim
SIM := $(XSAI_PERF_SIM)
GGML := $(LLAMA)/ggml
CPU := $(GGML)/src/ggml-cpu
ATTN ?= xsai
CORE ?= default
RTL_CONFIG ?= DefaultMatrix2TopsConfig
ROWS ?= $(if $(filter minimal MinimalMatrixConfig DefaultMatrix2Tops64Config,$(CORE) $(RTL_CONFIG)),64,128)
WARMUP ?= 0
REPS ?= 1
ifneq ($(origin FIRMWARE),undefined)
$(error FIRMWARE was removed; drop it and set PRELOAD_MIB=1024 or 2048 to match the loader)
endif
# The dense layer fits both loaders. Keep the larger pool for the vocabulary
# head and for kernels with a user-selected workspace unless explicitly sized.
PRELOAD_MIB ?= $(if $(filter layer-dense,$(SCOPE)-$(FIXTURE)),1024,2048)
ifeq ($(PRELOAD_MIB),1024)
ifneq ($(filter model-zero layer-zero,$(SCOPE)-$(FIXTURE)),)
$(error $(SCOPE)-$(FIXTURE) exceeds the 64 MiB pool; use PRELOAD_MIB=2048 only with a 2 GiB loader)
endif
else ifneq ($(PRELOAD_MIB),2048)
$(error PRELOAD_MIB must be 1024 or 2048)
endif
ifeq ($(filter $(PP)-$(TG),128-1 128-0 256-0),)
$(error use PP=128 TG=0/1 or PP=256 TG=0 with the fixed 256-slot KV)
endif
ifneq ($(ATTN),xsai)
$(error BACKEND=xsai uses the scheduler; do not override ATTN)
endif
KCFLAGS_EXTRA := -DAM_XSAI -DAM_SCOPE_$(SCOPE)=1 '-DAM_SCOPE="$(SCOPE)"' \
    -DAM_PRELOAD_MIB=$(PRELOAD_MIB) -DAM_TILE=$(ROWS) \
    -DAM_DENSE=$(if $(filter dense,$(FIXTURE)),1,0) -DAM_WORKSPACE=$(WORKSPACE) \
    $(if $(filter 1,$(FUSED_Q8)),-DGGML_XSAI_FUSED_Q8 -DGGML_XSAI_PROJECTIONS)
ifeq ($(filter $(CORE),default minimal),)
$(error CORE must be default or minimal)
endif
OUT := $(CURDIR)/build/am-pp$(PP)-tg$(TG)-xsai-fa-$(WEIGHTS)-m$(ROWS)-e$(EXPOSE_GLU)-kv-$(KV)-$(SCOPE)-$(FIXTURE)-ws$(WORKSPACE)-f$(FUSED_Q8)-w$(WARMUP)-r$(REPS)-ram$(PRELOAD_MIB)
NAME := $(OUT)/llama-bench-am
CC := $(LLVM_HOME)/bin/clang
CXX := $(LLVM_HOME)/bin/clang++
LD := $(LLVM_HOME)/bin/ld.lld
OBJCOPY := $(LLVM_HOME)/bin/llvm-objcopy
LIBGCC = $(shell $(RISCV)/bin/riscv64-unknown-linux-gnu-gcc -print-libgcc-file-name)
TARGET := --target=riscv64-unknown-linux-gnu --sysroot=$(SYSROOT) --gcc-toolchain=$(RISCV) \
          -mcmodel=medany -mabi=lp64d -mno-relax -fno-pic -fno-pie -fno-stack-protector \
          -ftls-model=local-exec -ffunction-sections -fdata-sections -MMD -MP
KCFLAGS := $(TARGET) -march=rv64gcv_zfh_zvfh_zames_zmasync_zvl128b_zicbop_zihintpause \
           -O3 -gline-tables-only -DNDEBUG -D_GNU_SOURCE -I$(GGML)/include -I$(GGML)/src \
           -I$(CPU) -I$(GGML) -Iinclude $(KCFLAGS_EXTRA)
AMFLAGS := $(TARGET) -march=rv64gc -O2 -ffreestanding -fno-builtin \
           -D__ISA_RISCV64__ -D__PLATFORM_XS__ -D__ARCH_RISCV64_XS \
           '-DARCH_H="arch/riscv64-xs.h"' '-DISA_H="riscv.h"' \
           -I$(AM_HOME)/am -I$(AM_HOME)/am/include -I$(AM_HOME)/am/src/xs/include \
           -I$(AM_HOME)/am/src/nemu/include -I$(AM_HOME)/libs/klib/include
BASE_OBJS := $(addprefix $(OUT)/,ggml.o ggml-quants.o cpu-quants.o riscv-quants.o vec.o)
AM_OBJS := $(addprefix $(OUT)/,start.o trm.o uartlite.o printf.o string.o atomic.o)
HOST_LIBS := $(HOST_BUILD)/common/libcommon.a $(HOST_BUILD)/src/libllama.a \
             $(addprefix $(HOST_BUILD)/ggml/src/,libggml.a libggml-cpu.a libggml-base.a)
LIMIT ?= $(if $(filter model,$(SCOPE)),30000000000,5000000000)
HOST_JOBS ?= 8
ifneq ($(strip $(RTL_CONFIG)),)
ifneq ($(CORE),default)
$(error RTL_CONFIG cannot be combined with CORE=minimal)
endif
ifneq ($(filter MinimalMatrixConfig DefaultMatrix2Tops64Config,$(RTL_CONFIG)),)
ifneq ($(ROWS),64)
$(error $(RTL_CONFIG) requires ROWS=64; software tile exceeds matrix capacity)
endif
endif
SIM_PROFILE := --rtl-config "$(RTL_CONFIG)"
else
SIM_PROFILE := --matrix-rows $(ROWS) $(if $(filter minimal,$(CORE)),--minimal-core)
endif
RUN_FLAGS := --ram-mib $(PRELOAD_MIB) $(SIM_PROFILE) --live --limit $(LIMIT)

$(OUT):
	mkdir -p $@

ifeq ($(HOST_BUILD),$(DEFAULT_HOST))
# Private static CPU libraries; no rootfs, target syscalls or target C++ runtime.
$(HOST_BUILD)/CMakeCache.txt: $(LLAMA)/CMakeLists.txt | $(OUT)
	cmake -S $(LLAMA) -B $(HOST_BUILD) -DCMAKE_BUILD_TYPE=Release \
	    -DCMAKE_CXX_COMPILER=$(HOST_CXX) -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF \
	    -DGGML_BLAS=OFF -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
	    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_HTTPLIB=OFF

.PHONY: host-libs
host-libs: $(HOST_BUILD)/CMakeCache.txt
	+cmake --build $(HOST_BUILD) --target common $(if $(findstring jobserver,$(MAKEFLAGS)),,--parallel $(HOST_JOBS))

$(HOST_LIBS): | host-libs
endif

$(OUT)/native.o: $(LLAMA)/tools/llama-bench/llama-bench.cpp | $(OUT)
	$(HOST_CXX) -std=c++17 -O3 -MMD -MP -DNDEBUG -DGGML_USE_CPU -Dmain=native_llama_bench \
	    -I$(LLAMA)/include -I$(GGML)/include -I$(LLAMA)/common -I$(LLAMA)/vendor -c $< -o $@
$(OUT)/export: host/export.cpp include/plan.h $(OUT)/native.o $(HOST_LIBS) | $(OUT)
	@if test -f "$(HOST_BUILD)/CMakeCache.txt"; then \
	    grep -Fxq "CMAKE_HOME_DIRECTORY:INTERNAL=$(abspath $(LLAMA))" "$(HOST_BUILD)/CMakeCache.txt" || \
	    { echo 'HOST_BUILD was configured for a different LLAMA source directory' >&2; exit 1; }; fi
	$(HOST_CXX) -std=c++17 -O2 -MMD -MP $(KCFLAGS_EXTRA) -Iinclude -I$(LLAMA)/include -I$(GGML)/include $< $(OUT)/native.o \
	    -Wl,--wrap=llama_decode,--wrap=llama_model_load_from_file,--wrap=ggml_backend_sched_graph_compute_async \
	    -Wl,--start-group $(HOST_LIBS) $(wildcard $(HOST_BUILD)/vendor/cpp-httplib/libcpp-httplib.a) \
	    -Wl,--end-group -ldl -lm -pthread -o $@

COMBINED := -p 0 -n 0 -pg $(PP),$(TG)
$(OUT)/plan.bin: $(OUT)/export $(MODEL)
	$< "$@" --fake-like "$(MODEL)" $(if $(filter 1,$(TG)),$(COMBINED),-p $(PP) -n 0) \
	    -b $(PP) -ub $(PP) -t 1 -ngl 0 -nkvo 1 -fa 1 -ctk f16 -ctv f16 -r 1 --no-warmup --estimate-layers 0

ifeq ($(FIXTURE),dense)
$(OUT)/fixture.bin: host/oracle.py host/manifest.py $(OUT)/plan.bin
	OPENBLAS_NUM_THREADS=1 python3 -B host/oracle.py $(WEIGHTS) $(OUT)/plan.bin $@ $(SCOPE)
$(OUT)/plan.o: $(OUT)/fixture.bin
$(OUT)/bench.o: KCFLAGS += '-DAM_FIXTURE_SHA256="$(shell sha256sum "$(OUT)/fixture.bin" | cut -d" " -f1)"'
$(OUT)/plan.o: AMFLAGS += '-DFIXTURE_FILE="$(OUT)/fixture.bin"'
endif
$(OUT)/plan.o: src/plan.S $(OUT)/plan.bin
	$(CC) $(AMFLAGS) '-DPLAN_FILE="$(OUT)/plan.bin"' -c src/plan.S -o $@

vpath %.c $(AM_HOME)/am/src/noop/isa/riscv:$(AM_HOME)/am/src/noop/common:$(AM_HOME)/libs/klib/src
$(OUT)/start.o: src/entry.S | $(OUT)
	$(CC) $(AMFLAGS) -c $< -o $@
$(filter-out $(OUT)/start.o,$(AM_OBJS)): $(OUT)/%.o: %.c | $(OUT)
	$(CC) $(AMFLAGS) -c $< -o $@

$(OUT)/ggml.o: KCFLAGS += '-DGGML_VERSION="am"' '-DGGML_COMMIT="local"'
$(OUT)/ggml.o: $(GGML)/src/ggml.c
$(OUT)/ggml-quants.o: $(GGML)/src/ggml-quants.c
$(OUT)/cpu-quants.o: $(CPU)/quants.c
$(OUT)/riscv-quants.o: $(CPU)/arch/riscv/quants.c
$(OUT)/runtime.o: src/runtime.c
$(OUT)/bench.o: KCFLAGS += -ffreestanding -fbuiltin -DAM_PP=$(PP) -DAM_TG=$(TG) -DAM_WARMUP=$(WARMUP) -DAM_REPS=$(REPS)
$(OUT)/bench.o: src/bench.c include/plan.h
ifeq ($(FIXTURE),dense)
$(OUT)/bench.o: $(OUT)/fixture.bin
endif
$(filter-out $(OUT)/vec.o,$(BASE_OBJS)) $(OUT)/runtime.o $(OUT)/bench.o: | $(OUT)
	$(CC) $(KCFLAGS) -std=gnu11 -c $< -o $@
$(OUT)/vec.o: $(CPU)/vec.cpp | $(OUT)
	$(CXX) $(KCFLAGS) -std=c++17 -fno-exceptions -fno-rtti -c $< -o $@

include mk/cpu.mk
ifneq ($(filter-out model check-model,$(or $(MAKECMDGOALS),image)),)
include mk/xsai.mk
endif

$(NAME).elf: $(AM_OBJS) $(OUT)/plan.o $(OUT)/bench.o $(OUT)/runtime.o $(GUEST_LIBS) src/loader.ld
	$(LD) -melf64lriscv --gc-sections --no-relax $(WRAPS) --defsym=preload_mib=$(PRELOAD_MIB) -T src/loader.ld \
	    -Map=$(NAME).map -o $@ --start-group $(filter %.o %.a,$^) \
	    $(SYSROOT)/usr/lib/libm.a $(SYSROOT)/usr/lib/libc.a $(LIBGCC) --end-group
$(NAME).bin: $(NAME).elf
	$(OBJCOPY) -O binary $< $@

.PHONY: image plan objects run check model
image: $(NAME).bin
plan: $(OUT)/plan.bin
objects: $(BASE_OBJS) $(AM_OBJS)
ifeq ($(SIM),)
SIM_TARGET := build/xsai-perf-sim
SIM := $(MODEL_SRC)/$(SIM_TARGET)
model:
	$(MAKE) -C "$(MODEL_SRC)" CXX="$(HOST_CXX)" MODEL="$(SIM_TARGET)" all
else
model:
	@command -v "$(SIM)" >/dev/null || { echo "Simulator not found: $(SIM)" >&2; exit 1; }
endif
.PHONY: check-model
check-model: model $(OUT)/cmodel-isa.bin
	timeout 60 "$(SIM)" $(SIM_PROFILE) --verify $(OUT)/cmodel-isa.bin
$(OUT)/cmodel-isa.bin: $(MODEL_SRC)/tests/isa.S | $(OUT)
	$(CC) --target=riscv64-unknown-elf --ld-path=$(LD) -march=rv64gcv_zames_zmasync \
	    -nostdlib -Wl,-Ttext=0x80000000,--oformat=binary $< -o $@
check: check-model
run: image model
	"$(SIM)" $(RUN_FLAGS) $(if $(filter dense,$(FIXTURE)),--verify,--zero-matrix-stores) $(NAME).bin
check: image model
	python3 -B host/check.py $(PP) $(TG) xsai $(ROWS) $(WARMUP) $(REPS) \
	    --weights $(WEIGHTS) --expose-glu $(EXPOSE_GLU) --kv $(KV) --blas $(PROVIDER)/xsai-blas.a \
	    --scope $(SCOPE) --fixture $(FIXTURE) --workspace $(WORKSPACE) --fused-q8 $(FUSED_Q8) \
	    --preload-mib $(PRELOAD_MIB) "$(SIM)" $(RUN_FLAGS) $(NAME).bin

CONFIG_KEYS := LLAMA XSAI BLAS LLVM_HOME RISCV SYSROOT MODEL HOST_BUILD HOST_CXX AM_HOME BACKEND PP TG ATTN ROWS WARMUP REPS WEIGHTS EXPOSE_GLU KV SCOPE FIXTURE WORKSPACE FUSED_Q8 PRELOAD_MIB
.PHONY: force-config
$(OUT)/.build-config: force-config | $(OUT)
	@printf '%s\n' $(foreach key,$(CONFIG_KEYS),'$(key)=$($(key))') > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv $@.tmp $@; fi

$(BASE_OBJS) $(AM_OBJS) $(OPS_OBJS) $(XSAI_OBJS) $(EXTRA_OBJS) $(OUT)/ggml-alloc.o $(OUT)/runtime.o \
    $(OUT)/bench.o $(OUT)/native.o $(OUT)/export $(OUT)/plan.o $(OUT)/cmodel-isa.bin: \
    $(OUT)/.build-config Makefile mk/xsai.mk mk/cpu.mk
$(OUT)/manifest.json $(OUT)/manifest.h &: host/manifest.py $(OUT)/plan.bin
	python3 -B host/manifest.py $(OUT)/plan.bin $(OUT)/manifest.json $(OUT)/manifest.h
$(OUT)/bench.o: $(OUT)/plan.bin $(OUT)/manifest.h $(OUT)/manifest.json
$(OUT)/bench.o: KCFLAGS += -I$(OUT) '-DAM_KV="$(KV)"' '-DAM_FIXTURE="$(FIXTURE)"' -DAM_FUSED_Q8=$(FUSED_Q8)
$(OUT)/bench.o: KCFLAGS += '-DAM_GRAPH_SHA256="$(shell sha256sum "$(OUT)/plan.bin" | cut -d" " -f1)"'
ifneq ($(wildcard $(OUT)),)
-include $(shell find "$(OUT)" -maxdepth 1 -name '*.d' -newer Makefile)
endif
