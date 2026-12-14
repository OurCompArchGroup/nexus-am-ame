NAME = ame-gemm-quad-roll
SRCS = mat.c gemm.c
ARCH ?= riscv64-xs
export ARCH

GEMM_M ?= 256
GEMM_N ?= 256
GEMM_K ?= 256
GEMM_PRECISION ?= i8
GEMM_RUNS ?= 1
GEMM_ACCUMULATE ?= 0
GEMM_TRANSPOSE_A ?= 0
GEMM_TRANSPOSE_B ?= 1
GEMM_TRANSPOSE_C ?= 0

# Input width, mcfg0/1 (A), mcfg2/3 (B), mcfg4..7 (C), unsigned A/B.
precision_i4      :=  4  0  0  4  0 0
precision_i4su    :=  4  0  1  4  0 1
precision_i4us    :=  4  1  0  4  1 0
precision_i4u     :=  4  1  1  4  1 1
precision_i8      :=  8  2  2  4  0 0
precision_i8su    :=  8  2  3  4  0 1
precision_i8us    :=  8  3  2  4  1 0
precision_i8u     :=  8  3  3  4  1 1
precision_fp8e5m2 :=  8  7  7 12  0 0
precision_fp8e4m3 :=  8  8  8 12  0 0
precision_fp16    := 16  9  9 12  0 0
precision_bf16    := 16 10 10 12  0 0
precision_tf32    := 32 11 11 12  0 0
# Scale formats use their dedicated AME type codes and block sizes in K.
precision_nvfp4      :=  4  5  5 12 0 0 16
precision_mxfp4      :=  4  6  6 12 0 0 32
precision_mxint4     :=  4 13 13 12 0 0 32
precision_mxfp8e5m2  :=  8 14 14 12 0 0 32
precision_mxfp8e4m3  :=  8 15 15 12 0 0 32

precision := $(precision_$(GEMM_PRECISION))
ifeq ($(precision),)
$(error Unsupported GEMM_PRECISION '$(GEMM_PRECISION)')
endif

binary_options := GEMM_ACCUMULATE GEMM_TRANSPOSE_A GEMM_TRANSPOSE_B GEMM_TRANSPOSE_C
$(foreach option,$(binary_options),$(if $(filter 0 1,$($(option))),,$(error $(option) must be 0 or 1)))
ifeq ($(filter 1 2,$(GEMM_RUNS)),)
$(error GEMM_RUNS must be 1 or 2)
endif

CPPFLAGS += -DGEMM_M=$(GEMM_M) -DGEMM_N=$(GEMM_N) -DGEMM_K=$(GEMM_K)
CPPFLAGS += -DGEMM_PRECISION='"$(GEMM_PRECISION)"'
CPPFLAGS += -DGEMM_INPUT_BITS=$(word 1,$(precision))
CPPFLAGS += -DGEMM_A_TYPE=$(word 2,$(precision)) -DGEMM_B_TYPE=$(word 3,$(precision))
CPPFLAGS += -DGEMM_C_TYPE=$(word 4,$(precision))
CPPFLAGS += -DGEMM_A_UNSIGNED=$(word 5,$(precision)) -DGEMM_B_UNSIGNED=$(word 6,$(precision))
CPPFLAGS += -DGEMM_SCALE_GROUP=$(if $(word 7,$(precision)),$(word 7,$(precision)),0)
CPPFLAGS += -DGEMM_RUNS=$(GEMM_RUNS) $(foreach option,$(binary_options),-D$(option)=$($(option)))

config = m$(GEMM_M)-n$(GEMM_N)-k$(GEMM_K)-$(GEMM_PRECISION)-r$(GEMM_RUNS)-acc$(GEMM_ACCUMULATE)
layout = t$(GEMM_TRANSPOSE_A)$(GEMM_TRANSPOSE_B)$(GEMM_TRANSPOSE_C)
DST_DIR = build/$(ARCH)/$(config)-$(layout)
BINARY ?= $(abspath $(DST_DIR))/$(NAME)-$(ARCH)
PREBUILD += $(APP_DIR)/Makefile

MARCH = rv64gc_zba_zbb_zbc_zbs_zbkb_zbkc_zbkx_zknd_zkne_zknh_zkr_zksed_zksh_zkt_zames_zmasync
OBJDUMP_FLAGS ?= --mattr=+zames,+zmasync

include $(AM_HOME)/Makefile.app

OBJS += $(DST_DIR)/fixture.o
image: $(DST_DIR)/fixture.o

$(DST_DIR)/fixture.o: gen-fixture.py Makefile
	@mkdir -p $(dir $@)
	@python3 $< --m $(GEMM_M) --n $(GEMM_N) --k $(GEMM_K) \
	  --bits $(word 1,$(precision)) --atype $(word 2,$(precision)) \
	  --btype $(word 3,$(precision)) --ctype $(word 4,$(precision)) \
	  --group $(or $(word 7,$(precision)),0) --acc $(GEMM_ACCUMULATE) \
	  --ta $(GEMM_TRANSPOSE_A) --tb $(GEMM_TRANSPOSE_B) --tc $(GEMM_TRANSPOSE_C) > $@.s
	@$(AS) $(ASFLAGS) -c -o $@ $@.s

run-nemu run-emu: image
.PHONY: run-nemu run-emu
