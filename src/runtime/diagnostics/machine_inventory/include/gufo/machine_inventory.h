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

/* What the benchmarks record about the machine. */
typedef struct GufoMachineSummary {
  GufoMachineBytes fingerprint_id;
  GufoMachineBytes fingerprint_json;
  GufoMachineBytes kernel_release;
  GufoMachineBytes rocm_version;
  GufoMachineBytes gpu_architecture;
  uint32_t compute_units;
  GufoMachineBytes gpu_power_mode;
  GufoMachineBytes gpu_clock_state;
  uint64_t memory_total_bytes;
  uint64_t memory_available_bytes;
  GufoMachineBytes memory_type;
} GufoMachineSummary;
typedef void (*GufoMachineSummaryFn)(void* context,
                                     const GufoMachineSummary* summary);

/* Reads the machine and calls `result` once, with values lent for the call.
   Returns false, without a call, on invalid input or an internal failure. */
bool gufo_machine_summary(const GufoMachineHost* host, void* context,
                          GufoMachineSummaryFn result);

/* The fields a fingerprint ID covers, as an artifact names them. */
typedef struct GufoMachineCanonical {
  GufoMachineBytes schema_version;
  GufoMachineBytes cpp_standard;
  GufoMachineBytes cpu_architecture;
  uint32_t cpu_logical_cores;
  GufoMachineBytes cpu_model;
  uint32_t cpu_physical_cores;
  GufoMachineBytes cxx_compiler;
  GufoMachineBytes gpu_architecture;
  uint32_t gpu_compute_units;
  GufoMachineBytes gpu_driver;
  GufoMachineBytes gpu_name;
  GufoMachineBytes gpu_pci_id;
  GufoMachineBytes kernel_release;
  uint64_t memory_total_bytes;
  GufoMachineBytes memory_type;
  GufoMachineBytes rocm_version;
} GufoMachineCanonical;

/* Writes the 64 lower-case hexadecimal digits of their ID to `id`; false on
   invalid input or an internal failure. */
bool gufo_machine_fingerprint_id(const GufoMachineCanonical* canonical,
                                 uint8_t* id);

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
