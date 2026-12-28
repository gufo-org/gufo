#ifndef GUFO_MODELS_DEEPSEEK_V41_FLASH_ROCM_RESIDENT_API_H_
#define GUFO_MODELS_DEEPSEEK_V41_FLASH_ROCM_RESIDENT_API_H_

#include <cstdint>
#include <gufo/ext/platform/mapped_file.hpp>

/* Device setup and resident weight upload for the V4.1 runtime. Kernels are
 * declared in ds41_v41.h. */

#ifdef __cplusplus
extern "C" {
#endif

/* Selects the device and initializes the vendored MMQ tier. */
int ds41_gpu_init(void);
/* Frees every uploaded weight range and the MMQ tier. */
void ds41_gpu_cleanup(void);
/* Bytes of weights the next load uploads to the device, which decide their
 * placement; 0 takes the whole registered mapping. Streamed experts and
 * disk-read tensors are not uploaded. */
void ds41_gpu_set_resident_weight_bytes(uint64_t bytes);
/* Registers the model; `model_map` identifies it in later calls and
 * model_size is the extent of its combined shard layout. Weight ranges are
 * uploaded later by ds41_gpu_cache_model_range. */
int ds41_gpu_set_model_map_range(const void* model_map, uint64_t model_size,
                                 uint64_t map_offset, uint64_t map_size,
                                 uint64_t max_tensor_bytes);
/* The GGUF shards: each one's file, mapped bytes, and place in the combined
 * layout. Weight ranges are read through the files. */
int ds41_gpu_set_model_shards(const gufo::platform::PlatformFile* files,
                              const uint8_t* const* data,
                              const uint64_t* offsets, const uint64_t* sizes,
                              uint32_t count);
/* Uploads a weight range unless it is already resident. */
int ds41_gpu_cache_model_range(const void* model_map, uint64_t model_size,
                               uint64_t offset, uint64_t bytes,
                               const char* label);
/* Queues the upload of the `row_bytes` at `offset` and at every `stride` from
 * there, `rows` of them, one after the other to `device`. Only those bytes are
 * read. Returns a position for ds41_gpu_wait_upload, or 0 on failure. Any
 * thread may call these two once a range is cached. */
uint64_t ds41_gpu_upload_rows(const void* model_map, uint64_t offset,
                              uint64_t rows, uint64_t stride,
                              uint64_t row_bytes, void* device);
/* Waits until that upload is complete; 0 if any upload failed. */
int ds41_gpu_wait_upload(uint64_t position);
/* Logs the progress: `bytes` beside the ranges are loaded. */
void ds41_gpu_note_loading(uint64_t bytes);
/* Memory for a range that the caller fills: freed with the model or by
 * ds41_gpu_free_model_range, and found by ds41_gpu_model_ptr once it is
 * added. */
void* ds41_gpu_new_model_range(uint64_t bytes, const char* label);
void ds41_gpu_free_model_range(void* device);
void ds41_gpu_add_model_range(const void* model_map, uint64_t offset,
                              uint64_t bytes, void* device);
/* Waits for pending uploads and frees the staging buffers. */
int ds41_gpu_release_model_staging(void);
/* Device address of a model range, uploaded first if it is not resident yet;
 * NULL if the upload fails. */
const void* ds41_gpu_model_ptr(const void* model_map, uint64_t offset,
                               uint64_t bytes);

#ifdef __cplusplus
}
#endif

#endif  // GUFO_MODELS_DEEPSEEK_V41_FLASH_ROCM_RESIDENT_API_H_
