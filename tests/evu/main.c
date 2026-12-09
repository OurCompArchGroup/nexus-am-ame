#include <klib.h>
#include "evu_ops.h"

int main(void) {
  xv_enable_m(0);
  if (xv_init(512, XV_CAP_RETURNED_VL)) {
    printf("[EVU] unsupported EVU configuration\n");
    return 1;
  }

  const struct {
    const char *name;
    int (*run)(void);
  } groups[] = {
    {"arithmetic", test_arithmetic}, {"reduce", test_reduce},
    {"shuffle", test_shuffle}, {"SFU", test_sfu},
  };
  int failed = 0;
  for (unsigned i = 0; i < sizeof(groups) / sizeof(groups[0]); i++) {
    int result = groups[i].run();
    printf("[EVU] %s %s\n", groups[i].name, result ? "FAIL" : "PASS");
    failed |= result != 0;
  }
  return failed;
}
