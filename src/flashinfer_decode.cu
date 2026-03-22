#include "minimal_decode/flashinfer_decode.h"

#include <flashinfer/attention/decode.cuh>
#include <flashinfer/attention/default_decode_params.cuh>
#include <flashinfer/attention/default_prefill_params.cuh>
#include <flashinfer/attention/prefill.cuh>
#include <flashinfer/page.cuh>

#include <cmath>
#include <iostream>
#include <vector>

namespace minimal_decode {
namespace {

using flashinfer::BatchDecodeParams;
using flashinfer::BatchPrefillPagedParams;
using flashinfer::MaskMode;
using flashinfer::paged_kv_t;
using flashinfer::QKVLayout;

constexpr int32_t kHeadDim = 128;

struct MinimalAttentionVariant {
  static constexpr bool use_softmax = true;

  uint32_t qo_len = 0;
  uint32_t kv_len = 0;
  uint32_t window_left = 0;
  float sm_scale_log2 = 0.0f;

  template <typename Params>
  __device__ __host__ MinimalAttentionVariant(const Params& params, uint32_t batch_idx,
                                              uint8_t* /*smem_ptr*/) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    window_left = (params.window_left >= 0) ? params.window_left : kv_len;
    sm_scale_log2 = params.sm_scale * flashinfer::math::log2e;
  }

  template <typename Params, typename T>
  __device__ __forceinline__ T LogitsTransform(const Params& /*params*/, T logits,
                                               uint32_t /*batch_idx*/, uint32_t /*qo_idx*/,
                                               uint32_t /*kv_idx*/, uint32_t /*qo_head_idx*/,
                                               uint32_t /*kv_head_idx*/) {
    return logits;
  }

  template <typename Params>
  __device__ __forceinline__ bool LogitsMask(const Params& /*params*/, uint32_t /*batch_idx*/,
                                             uint32_t /*qo_idx*/, uint32_t /*kv_idx*/,
                                             uint32_t /*qo_head_idx*/,
                                             uint32_t /*kv_head_idx*/) {
    return true;
  }

  template <typename Params, typename T_M>
  __device__ __forceinline__ void update_m_d(const Params& /*params*/, uint32_t /*kv_tile_idx*/,
                                             uint32_t /*qo_head_idx*/, T_M& /*m*/, float& /*d*/,
                                             float& /*scale*/) {}

  template <typename Params, typename T, typename T_M>
  __device__ __forceinline__ T OutputTransform(const Params& /*params*/, T output,
                                               uint32_t /*batch_idx*/, uint32_t /*qo_idx*/,
                                               uint32_t /*qo_head_idx*/, T_M& m, float& d,
                                               float /*scale*/) {
    const float d_rcp = (m != -flashinfer::math::inf) ? flashinfer::math::ptx_rcp(d) : 0.f;
    return output * d_rcp;
  }
};

cudaError_t CopyVectorToDevice(const std::vector<int32_t>& host, int32_t** device_ptr) {
  if (host.empty()) {
    *device_ptr = nullptr;
    return cudaSuccess;
  }
  cudaError_t status = cudaMalloc(reinterpret_cast<void**>(device_ptr), host.size() * sizeof(int32_t));
  if (status != cudaSuccess) {
    return status;
  }
  status = cudaMemcpy(*device_ptr, host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  if (status != cudaSuccess) {
    cudaFree(*device_ptr);
    *device_ptr = nullptr;
    return status;
  }
  return cudaSuccess;
}

cudaError_t ValidateConfigOrError(const DecodeConfig& config) {
  if (config.batch_size <= 0 || config.num_qo_heads <= 0 || config.num_kv_heads <= 0 ||
      config.page_size <= 0) {
    return cudaErrorInvalidValue;
  }
  if (config.head_dim != kHeadDim) {
    return cudaErrorInvalidValue;
  }
  if (config.num_qo_heads % config.num_kv_heads != 0) {
    return cudaErrorInvalidValue;
  }
  const int32_t group_size = config.num_qo_heads / config.num_kv_heads;
  if (!(group_size == 1 || group_size == 2 || group_size == 3 || group_size == 4 || group_size == 8)) {
    return cudaErrorInvalidValue;
  }
  if (config.logits_soft_cap != 0.0f) {
    return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

template <flashinfer::PosEncodingMode POS_ENCODING_MODE>
cudaError_t RunCudaCoreDecodeImpl(const DecodeConfig& config, const DecodePlan& plan,
                                  const PagedKVCache& kv, const __half* q, __half* o, float* lse,
                                  cudaStream_t stream) {
  using Params = BatchDecodeParams<__half, __half, __half, int32_t>;
  Params params;
  params.q = const_cast<__half*>(q);
  params.o = o;
  params.lse = lse;
  params.padded_batch_size = static_cast<uint32_t>(config.batch_size);
  params.num_qo_heads = static_cast<uint32_t>(config.num_qo_heads);
  params.q_stride_n = config.num_qo_heads * config.head_dim;
  params.q_stride_h = config.head_dim;
  params.window_left = -1;
  params.sm_scale = config.sm_scale > 0.0f ? config.sm_scale : 1.0f / std::sqrt(float(config.head_dim));
  params.rope_rcp_scale = 1.0f / config.rope_scale;
  params.rope_rcp_theta = 1.0f / config.rope_theta;
  params.request_indices = plan.request_indices;
  params.kv_tile_indices = plan.kv_tile_indices;
  params.o_indptr = plan.o_indptr;
  params.kv_chunk_size_ptr = plan.kv_chunk_size_ptr;
  params.block_valid_mask = nullptr;
  params.partition_kv = false;

  paged_kv_t<__half, int32_t> paged_kv(config.num_kv_heads, config.page_size, config.head_dim,
                                       config.batch_size, QKVLayout::kNHD, kv.k_data, kv.v_data,
                                       kv.indices, kv.indptr, kv.last_page_len);
  params.paged_kv = paged_kv;

  return flashinfer::BatchDecodeWithPagedKVCacheDispatched<kHeadDim, POS_ENCODING_MODE,
                                                           MinimalAttentionVariant, Params>(
      params, nullptr, nullptr, /*enable_pdl=*/false, stream);
}

template <flashinfer::PosEncodingMode POS_ENCODING_MODE, uint32_t CTA_TILE_Q>
cudaError_t RunTensorCoreDecodeImpl(const DecodeConfig& config, const DecodePlan& plan,
                                    const PagedKVCache& kv, const __half* q, __half* o, float* lse,
                                    cudaStream_t stream) {
  using Params = BatchPrefillPagedParams<__half, __half, __half, int32_t>;
  Params params;
  params.q = const_cast<__half*>(q);
  params.paged_kv = paged_kv_t<__half, int32_t>(config.num_kv_heads, config.page_size, config.head_dim,
                                                config.batch_size, QKVLayout::kNHD, kv.k_data, kv.v_data,
                                                kv.indices, kv.indptr, kv.last_page_len);
  params.q_indptr = plan.q_indptr;
  params.o = o;
  params.lse = lse;
  params.group_size = flashinfer::uint_fastdiv(config.num_qo_heads / config.num_kv_heads);
  params.num_qo_heads = config.num_qo_heads;
  params.q_stride_n = config.num_qo_heads * config.head_dim;
  params.q_stride_h = config.head_dim;
  params.window_left = -1;
  params.sm_scale = config.sm_scale > 0.0f ? config.sm_scale : 1.0f / std::sqrt(float(config.head_dim));
  params.rope_rcp_scale = 1.0f / config.rope_scale;
  params.rope_rcp_theta = 1.0f / config.rope_theta;
  params.request_indices = plan.request_indices;
  params.qo_tile_indices = plan.qo_tile_indices;
  params.kv_tile_indices = plan.kv_tile_indices;
  params.o_indptr = plan.o_indptr;
  params.block_valid_mask = nullptr;
  params.kv_chunk_size_ptr = plan.kv_chunk_size_ptr;
  params.max_total_num_rows = config.batch_size;
  params.total_num_rows = nullptr;
  params.padded_batch_size = config.batch_size;
  params.partition_kv = false;

  return flashinfer::BatchPrefillWithPagedKVCacheDispatched<CTA_TILE_Q, kHeadDim, kHeadDim,
                                                            POS_ENCODING_MODE,
                                                            /*USE_FP16_QK_REDUCTION=*/false,
                                                            MaskMode::kNone, MinimalAttentionVariant,
                                                            Params>(params, nullptr, nullptr,
                                                                    /*enable_pdl=*/false, stream);
}

template <flashinfer::PosEncodingMode POS_ENCODING_MODE>
cudaError_t RunTensorCoreDecodeForPos(const DecodeConfig& config, const DecodePlan& plan,
                                      const PagedKVCache& kv, const __half* q, __half* o,
                                      float* lse, cudaStream_t stream) {
  constexpr uint32_t kCtaTileQ = 16;
  return RunTensorCoreDecodeImpl<POS_ENCODING_MODE, kCtaTileQ>(config, plan, kv, q, o, lse, stream);
}

template <typename Fn>
cudaError_t DispatchPosEncoding(PosEncodingMode mode, Fn&& fn) {
  switch (mode) {
    case PosEncodingMode::kNone:
      return fn(std::integral_constant<flashinfer::PosEncodingMode, flashinfer::PosEncodingMode::kNone>{});
    case PosEncodingMode::kRoPELlama:
      return fn(std::integral_constant<flashinfer::PosEncodingMode, flashinfer::PosEncodingMode::kRoPELlama>{});
  }
  return cudaErrorInvalidValue;
}

}  // namespace

const char* DescribeConfigValidationError(const DecodeConfig& config) {
  if (config.batch_size <= 0 || config.num_qo_heads <= 0 || config.num_kv_heads <= 0 ||
      config.page_size <= 0) {
    return "batch_size, num_qo_heads, num_kv_heads, and page_size must be positive";
  }
  if (config.head_dim != kHeadDim) {
    return "minimal example only supports head_dim=128";
  }
  if (config.num_qo_heads % config.num_kv_heads != 0) {
    return "num_qo_heads must be divisible by num_kv_heads";
  }
  const int32_t group_size = config.num_qo_heads / config.num_kv_heads;
  if (!(group_size == 1 || group_size == 2 || group_size == 3 || group_size == 4 || group_size == 8)) {
    return "group_size must be one of {1,2,3,4,8}";
  }
  if (config.logits_soft_cap != 0.0f) {
    return "minimal example only supports logits_soft_cap=0";
  }
  return nullptr;
}

cudaError_t CreateDecodePlan(const DecodeConfig& config, DecodePlan* plan) {
  if (plan == nullptr) {
    return cudaErrorInvalidValue;
  }
  cudaError_t status = ValidateConfigOrError(config);
  if (status != cudaSuccess) {
    return status;
  }

  std::vector<int32_t> request_indices(config.batch_size);
  std::vector<int32_t> kv_tile_indices(config.batch_size, 0);
  std::vector<int32_t> qo_tile_indices(config.batch_size, 0);
  std::vector<int32_t> q_indptr(config.batch_size + 1);
  std::vector<int32_t> o_indptr(config.batch_size + 1);
  for (int32_t i = 0; i < config.batch_size; ++i) {
    request_indices[i] = i;
    q_indptr[i] = i;
    o_indptr[i] = i;
  }
  q_indptr[config.batch_size] = config.batch_size;
  o_indptr[config.batch_size] = config.batch_size;
  const std::vector<int32_t> kv_chunk_size = {config.page_size};

  plan->batch_size = config.batch_size;
  status = CopyVectorToDevice(request_indices, &plan->request_indices);
  if (status != cudaSuccess) return status;
  status = CopyVectorToDevice(kv_tile_indices, &plan->kv_tile_indices);
  if (status != cudaSuccess) return status;
  status = CopyVectorToDevice(qo_tile_indices, &plan->qo_tile_indices);
  if (status != cudaSuccess) return status;
  status = CopyVectorToDevice(q_indptr, &plan->q_indptr);
  if (status != cudaSuccess) return status;
  status = CopyVectorToDevice(o_indptr, &plan->o_indptr);
  if (status != cudaSuccess) return status;
  status = CopyVectorToDevice(kv_chunk_size, &plan->kv_chunk_size_ptr);
  return status;
}

cudaError_t DestroyDecodePlan(DecodePlan* plan) {
  if (plan == nullptr) {
    return cudaSuccess;
  }
  cudaFree(plan->request_indices);
  cudaFree(plan->kv_tile_indices);
  cudaFree(plan->qo_tile_indices);
  cudaFree(plan->q_indptr);
  cudaFree(plan->o_indptr);
  cudaFree(plan->kv_chunk_size_ptr);
  *plan = {};
  return cudaSuccess;
}

cudaError_t RunDecode(const DecodeConfig& config, const DecodePlan& plan, const PagedKVCache& kv,
                      const __half* q, __half* o, float* lse, cudaStream_t stream) {
  cudaError_t status = ValidateConfigOrError(config);
  if (status != cudaSuccess) {
    if (const char* msg = DescribeConfigValidationError(config)) {
      std::cerr << "Invalid decode config: " << msg << std::endl;
    }
    return status;
  }
  if (plan.batch_size != config.batch_size || q == nullptr || o == nullptr || kv.k_data == nullptr ||
      kv.v_data == nullptr || kv.indices == nullptr || kv.indptr == nullptr || kv.last_page_len == nullptr) {
    return cudaErrorInvalidValue;
  }

  if (stream == nullptr) {
    stream = 0;
  }

  status = DispatchPosEncoding(config.pos_encoding_mode, [&](auto pos_mode_c) {
    constexpr flashinfer::PosEncodingMode kPosMode = decltype(pos_mode_c)::value;
    if (config.use_tensor_cores) {
      return RunTensorCoreDecodeForPos<kPosMode>(config, plan, kv, q, o, lse, stream);
    }
    return RunCudaCoreDecodeImpl<kPosMode>(config, plan, kv, q, o, lse, stream);
  });

  return status;
}

}  // namespace minimal_decode
