#ifndef MINIMAL_DECODE_FLASHINFER_DECODE_H_
#define MINIMAL_DECODE_FLASHINFER_DECODE_H_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace minimal_decode {

enum class PosEncodingMode {
  kNone = 0,
  kRoPELlama = 1,
};

struct DecodeConfig {
  int32_t batch_size = 0;
  int32_t num_qo_heads = 0;
  int32_t num_kv_heads = 0;
  int32_t head_dim = 128;
  int32_t page_size = 0;
  bool use_tensor_cores = false;
  PosEncodingMode pos_encoding_mode = PosEncodingMode::kNone;
  float logits_soft_cap = 0.0f;
  float sm_scale = 0.0f;
  float rope_scale = 1.0f;
  float rope_theta = 1.0e4f;
};

struct PagedKVCache {
  __half* k_data = nullptr;
  __half* v_data = nullptr;
  int32_t* indices = nullptr;
  int32_t* indptr = nullptr;
  int32_t* last_page_len = nullptr;
};

struct DecodePlan {
  int32_t batch_size = 0;
  int32_t* request_indices = nullptr;
  int32_t* kv_tile_indices = nullptr;
  int32_t* qo_tile_indices = nullptr;
  int32_t* q_indptr = nullptr;
  int32_t* o_indptr = nullptr;
  int32_t* kv_chunk_size_ptr = nullptr;
};

cudaError_t CreateDecodePlan(const DecodeConfig& config, DecodePlan* plan);
cudaError_t DestroyDecodePlan(DecodePlan* plan);

cudaError_t RunDecode(const DecodeConfig& config, const DecodePlan& plan, const PagedKVCache& kv,
                      const __half* q, __half* o, float* lse = nullptr,
                      cudaStream_t stream = nullptr);

const char* DescribeConfigValidationError(const DecodeConfig& config);

}  // namespace minimal_decode

#endif  // MINIMAL_DECODE_FLASHINFER_DECODE_H_
