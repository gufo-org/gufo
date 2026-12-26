#ifndef GUFO_MACHINE_INVENTORY_H_
#define GUFO_MACHINE_INVENTORY_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bytes lent for a call; null only when empty. */
typedef struct GufoMachineBytes {
  const uint8_t* data;
  size_t len;
} GufoMachineBytes;

typedef struct GufoMachineHipDevice {
  GufoMachineBytes pci_slot; /* empty when HIP does not tell */
  bool has_properties;       /* without them the rest is unset */
  GufoMachineBytes name;
  GufoMachineBytes arch;
  uint64_t memory_bytes;
  uint32_t processors;
} GufoMachineHipDevice;

/* What the kernel's files do not tell. */
typedef struct GufoMachineHost {
  GufoMachineBytes os_name;        /* "Linux" or "Windows" */
  GufoMachineBytes kernel_release; /* null data when unknown */
  /* The OS's own values, used where there is no /proc. */
  bool has_cpu;
  GufoMachineBytes cpu_model;
  GufoMachineBytes cpu_vendor;
  uint32_t logical_cores;
  uint32_t physical_cores;
  bool has_memory;
  uint64_t memory_total_bytes;
  uint64_t memory_available_bytes;
  bool hip_compiled;
  GufoMachineBytes hip_error; /* its name; empty when HIP runs */
  const GufoMachineHipDevice* hip_devices;
  size_t hip_device_count;
  GufoMachineBytes engine_revision;
  GufoMachineBytes cxx_compiler;
  GufoMachineBytes rocm_version;
} GufoMachineHost;

/* Writes the machine's fingerprint, 64 lower-case hexadecimal digits, to `id`
   and the GPU's compute units; false on invalid input or an internal
   failure. */
bool gufo_machine_fingerprint(const GufoMachineHost* host, uint8_t* id,
                              uint32_t* compute_units);

/* The amdgpu memory counters of one card. */
typedef struct GufoMachineGtt {
  uint64_t total_bytes;
  uint64_t used_bytes;
  uint64_t vram_bytes; /* 0 when the driver does not report it */
} GufoMachineGtt;

/* The counters of card `index` among those that have them, in the order of
   their names; false past the last. */
bool gufo_machine_gtt(size_t index, GufoMachineGtt* gtt);

/* The rules of src/runtime/hip/arch.hpp, for the test that compares them.
   Static text; empty for a PCI id that is not RDNA 3.5. */
GufoMachineBytes gufo_machine_pci_target(GufoMachineBytes pci_id);
GufoMachineBytes gufo_machine_memory_type(GufoMachineBytes arch);
GufoMachineBytes gufo_machine_product(GufoMachineBytes arch,
                                      GufoMachineBytes gpu_name,
                                      GufoMachineBytes cpu_model);

#ifdef __cplusplus
}
#endif

#endif /* GUFO_MACHINE_INVENTORY_H_ */
