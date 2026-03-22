#ifndef MINIMAL_DECODE_TESTING_UTILS_H_
#define MINIMAL_DECODE_TESTING_UTILS_H_

#include "minimal_decode/flashinfer_decode.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace minimal_decode::testing {

enum class BackendMode {
  kCuda,
  kTensor,
  kBoth,
};

struct WorkloadOptions {
  std::string name = "custom";
  int32_t batch_size = 4;
  int32_t num_qo_heads = 16;
  int32_t num_kv_heads = 4;
  int32_t kv_len = 128;
  int32_t page_size = 16;
  int32_t head_dim = 128;
  bool use_rope = false;
  float sm_scale = 0.0f;
  float rope_scale = 1.0f;
  float rope_theta = 1.0e4f;
  int32_t seed = 42;
  int32_t repeat = 1;
  BackendMode backend_mode = BackendMode::kCuda;
  bool validate_reference = true;
  bool validate_backends = false;
  bool validate_reference_explicit = false;
  bool validate_backends_explicit = false;
  float reference_max_abs_threshold = 2.0e-2f;
  float reference_mean_abs_threshold = 5.0e-3f;
  float backend_max_abs_threshold = 2.0e-2f;
  bool verbose = true;
};

struct WorkloadMetrics {
  bool ran_cuda = false;
  bool ran_tensor = false;
  float cuda_max_abs_err = 0.0f;
  float cuda_mean_abs_err = 0.0f;
  float tensor_max_abs_err = 0.0f;
  float tensor_mean_abs_err = 0.0f;
  float backend_max_abs_err = 0.0f;
};

struct DeviceBuffers {
  __half* q = nullptr;
  __half* k = nullptr;
  __half* v = nullptr;
  __half* o_cuda = nullptr;
  __half* o_tensor = nullptr;
  float* lse = nullptr;
  int32_t* indices = nullptr;
  int32_t* indptr = nullptr;
  int32_t* last_page_len = nullptr;
};

inline float HalfToFloat(__half x) { return __half2float(x); }
inline __half FloatToHalf(float x) { return __float2half_rn(x); }

inline bool ParseBoolFlag(const char* arg, const char* name, bool* out) {
  const std::string prefix = std::string(name) + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *out = std::atoi(arg + prefix.size()) != 0;
  return true;
}

inline bool ParseIntFlag(const char* arg, const char* name, int32_t* out) {
  const std::string prefix = std::string(name) + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *out = std::atoi(arg + prefix.size());
  return true;
}

inline bool ParseFloatFlag(const char* arg, const char* name, float* out) {
  const std::string prefix = std::string(name) + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *out = std::strtof(arg + prefix.size(), nullptr);
  return true;
}

inline bool ParseStringFlag(const char* arg, const char* name, std::string* out) {
  const std::string prefix = std::string(name) + "=";
  if (std::strncmp(arg, prefix.c_str(), prefix.size()) != 0) {
    return false;
  }
  *out = arg + prefix.size();
  return true;
}

inline const char* BackendModeName(BackendMode mode) {
  switch (mode) {
    case BackendMode::kCuda:
      return "cuda";
    case BackendMode::kTensor:
      return "tensor";
    case BackendMode::kBoth:
      return "both";
  }
  return "unknown";
}

inline bool ParseBackendMode(const std::string& backend, BackendMode* mode) {
  if (backend == "cuda" || backend == "cuda-core") {
    *mode = BackendMode::kCuda;
    return true;
  }
  if (backend == "tensor" || backend == "tensor-core") {
    *mode = BackendMode::kTensor;
    return true;
  }
  if (backend == "both") {
    *mode = BackendMode::kBoth;
    return true;
  }
  return false;
}

inline void FinalizeWorkloadOptions(WorkloadOptions* opts) {
  if (opts->sm_scale == 0.0f) {
    opts->sm_scale = 1.0f / std::sqrt(float(opts->head_dim));
  }
  if (!opts->validate_backends_explicit) {
    opts->validate_backends = opts->backend_mode == BackendMode::kBoth;
  }
}

inline bool ParseCommonWorkloadArg(const char* arg, WorkloadOptions* opts, std::string* error) {
  std::string backend;
  if (ParseIntFlag(arg, "--batch-size", &opts->batch_size) ||
      ParseIntFlag(arg, "--num-qo-heads", &opts->num_qo_heads) ||
      ParseIntFlag(arg, "--num-kv-heads", &opts->num_kv_heads) ||
      ParseIntFlag(arg, "--kv-len", &opts->kv_len) ||
      ParseIntFlag(arg, "--page-size", &opts->page_size) ||
      ParseIntFlag(arg, "--head-dim", &opts->head_dim) ||
      ParseIntFlag(arg, "--seed", &opts->seed) ||
      ParseIntFlag(arg, "--repeat", &opts->repeat) ||
      ParseFloatFlag(arg, "--sm-scale", &opts->sm_scale) ||
      ParseFloatFlag(arg, "--rope-scale", &opts->rope_scale) ||
      ParseFloatFlag(arg, "--rope-theta", &opts->rope_theta) ||
      ParseFloatFlag(arg, "--reference-max-abs-threshold", &opts->reference_max_abs_threshold) ||
      ParseFloatFlag(arg, "--reference-mean-abs-threshold", &opts->reference_mean_abs_threshold) ||
      ParseFloatFlag(arg, "--backend-max-abs-threshold", &opts->backend_max_abs_threshold) ||
      ParseBoolFlag(arg, "--rope", &opts->use_rope) ||
      ParseBoolFlag(arg, "--verbose", &opts->verbose)) {
    return true;
  }
  if (ParseBoolFlag(arg, "--validate-reference", &opts->validate_reference)) {
    opts->validate_reference_explicit = true;
    return true;
  }
  if (ParseBoolFlag(arg, "--validate-backends", &opts->validate_backends)) {
    opts->validate_backends_explicit = true;
    return true;
  }
  if (ParseStringFlag(arg, "--backend", &backend)) {
    if (!ParseBackendMode(backend, &opts->backend_mode)) {
      *error = "unsupported backend: " + backend;
      return false;
    }
    return true;
  }
  if (std::strncmp(arg, "--use-tensor-core=", 18) == 0) {
    *error = "deprecated argument: --use-tensor-core. Use --backend=cuda or --backend=tensor.";
    return false;
  }
  if (std::strncmp(arg, "--compare-backends=", 19) == 0) {
    *error = "deprecated argument: --compare-backends. Use --backend=both.";
    return false;
  }
  return false;
}

inline void PrintCommonWorkloadUsage(std::ostream& os) {
  os << "  --batch-size=<int>\n"
     << "  --num-qo-heads=<int>\n"
     << "  --num-kv-heads=<int>\n"
     << "  --kv-len=<int>\n"
     << "  --page-size=<int>\n"
     << "  --head-dim=<int>\n"
     << "  --backend=cuda|tensor|both\n"
     << "  --rope=0|1\n"
     << "  --sm-scale=<float>\n"
     << "  --rope-scale=<float>\n"
     << "  --rope-theta=<float>\n"
     << "  --seed=<int>\n"
     << "  --repeat=<int>\n"
     << "  --validate-reference=0|1\n"
     << "  --validate-backends=0|1\n"
     << "  --reference-max-abs-threshold=<float>\n"
     << "  --reference-mean-abs-threshold=<float>\n"
     << "  --backend-max-abs-threshold=<float>\n"
     << "  --verbose=0|1\n";
}

inline void ApplyLlamaRope(const std::vector<float>& in, int32_t pos, float rope_scale,
                           float rope_theta, std::vector<float>* out) {
  const int32_t head_dim = static_cast<int32_t>(in.size());
  *out = in;
  const float rcp_scale = 1.0f / rope_scale;
  const float rcp_theta = 1.0f / rope_theta;
  for (int32_t i = 0; i < head_dim / 2; ++i) {
    const int32_t pair_idx = i + head_dim / 2;
    const int32_t dim_idx = 2 * (i / 2);
    const float freq = rcp_scale * std::pow(rcp_theta, float(dim_idx) / float(head_dim));
    float sinv;
    float cosv;
    sincosf(float(pos) * freq, &sinv, &cosv);
    const float left = in[i];
    const float right = in[pair_idx];
    (*out)[i] = left * cosv - right * sinv;
    (*out)[pair_idx] = right * cosv + left * sinv;
  }
}

inline void FillWorkloadData(const WorkloadOptions& opts, const DecodeConfig& cfg,
                             std::vector<__half>* h_q, std::vector<__half>* h_k,
                             std::vector<__half>* h_v, std::vector<int32_t>* h_indices,
                             std::vector<int32_t>* h_indptr,
                             std::vector<int32_t>* h_last_page_len) {
  std::mt19937 rng(opts.seed);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const int32_t num_pages_per_seq = (opts.kv_len + opts.page_size - 1) / opts.page_size;
  const int32_t total_pages = num_pages_per_seq * opts.batch_size;
  const int64_t q_elems = int64_t(opts.batch_size) * opts.num_qo_heads * cfg.head_dim;
  const int64_t kv_elems = int64_t(total_pages) * opts.page_size * opts.num_kv_heads * cfg.head_dim;
  h_q->resize(q_elems);
  h_k->resize(kv_elems);
  h_v->resize(kv_elems);
  for (auto& x : *h_q) x = FloatToHalf(dist(rng));
  for (auto& x : *h_k) x = FloatToHalf(dist(rng));
  for (auto& x : *h_v) x = FloatToHalf(dist(rng));
  h_indices->resize(total_pages);
  h_indptr->resize(opts.batch_size + 1);
  h_last_page_len->assign(opts.batch_size, (opts.kv_len - 1) % opts.page_size + 1);
  for (int32_t i = 0; i < total_pages; ++i) (*h_indices)[i] = i;
  for (int32_t i = 0; i <= opts.batch_size; ++i) (*h_indptr)[i] = i * num_pages_per_seq;
}

inline void FreeBuffers(DeviceBuffers* buffers) {
  cudaFree(buffers->q);
  cudaFree(buffers->k);
  cudaFree(buffers->v);
  cudaFree(buffers->o_cuda);
  cudaFree(buffers->o_tensor);
  cudaFree(buffers->lse);
  cudaFree(buffers->indices);
  cudaFree(buffers->indptr);
  cudaFree(buffers->last_page_len);
  *buffers = {};
}

inline bool CheckCuda(cudaError_t status, const char* what, std::string* error) {
  if (status == cudaSuccess) {
    return true;
  }
  *error = std::string(what) + " failed: " + cudaGetErrorString(status);
  return false;
}

inline bool UploadWorkloadData(const WorkloadOptions& opts, const DecodeConfig& cfg,
                               const std::vector<__half>& h_q, const std::vector<__half>& h_k,
                               const std::vector<__half>& h_v,
                               const std::vector<int32_t>& h_indices,
                               const std::vector<int32_t>& h_indptr,
                               const std::vector<int32_t>& h_last_page_len, DeviceBuffers* buffers,
                               std::string* error) {
  const int32_t num_pages_per_seq = (opts.kv_len + opts.page_size - 1) / opts.page_size;
  const int32_t total_pages = num_pages_per_seq * opts.batch_size;
  const int64_t q_elems = int64_t(opts.batch_size) * opts.num_qo_heads * cfg.head_dim;
  const int64_t kv_elems = int64_t(total_pages) * opts.page_size * opts.num_kv_heads * cfg.head_dim;
  const int64_t out_elems = q_elems;

  if (!CheckCuda(cudaMalloc(&buffers->q, q_elems * sizeof(__half)), "cudaMalloc(q)", error) ||
      !CheckCuda(cudaMalloc(&buffers->k, kv_elems * sizeof(__half)), "cudaMalloc(k)", error) ||
      !CheckCuda(cudaMalloc(&buffers->v, kv_elems * sizeof(__half)), "cudaMalloc(v)", error) ||
      !CheckCuda(cudaMalloc(&buffers->o_cuda, out_elems * sizeof(__half)), "cudaMalloc(o_cuda)", error) ||
      !CheckCuda(cudaMalloc(&buffers->o_tensor, out_elems * sizeof(__half)), "cudaMalloc(o_tensor)", error) ||
      !CheckCuda(cudaMalloc(&buffers->lse, opts.batch_size * opts.num_qo_heads * sizeof(float)),
                 "cudaMalloc(lse)", error) ||
      !CheckCuda(cudaMalloc(&buffers->indices, total_pages * sizeof(int32_t)), "cudaMalloc(indices)", error) ||
      !CheckCuda(cudaMalloc(&buffers->indptr, (opts.batch_size + 1) * sizeof(int32_t)),
                 "cudaMalloc(indptr)", error) ||
      !CheckCuda(cudaMalloc(&buffers->last_page_len, opts.batch_size * sizeof(int32_t)),
                 "cudaMalloc(last_page_len)", error)) {
    FreeBuffers(buffers);
    return false;
  }

  const bool ok =
      CheckCuda(cudaMemcpy(buffers->q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice),
                "copy q", error) &&
      CheckCuda(cudaMemcpy(buffers->k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice),
                "copy k", error) &&
      CheckCuda(cudaMemcpy(buffers->v, h_v.data(), h_v.size() * sizeof(__half), cudaMemcpyHostToDevice),
                "copy v", error) &&
      CheckCuda(cudaMemcpy(buffers->indices, h_indices.data(), h_indices.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                "copy indices", error) &&
      CheckCuda(cudaMemcpy(buffers->indptr, h_indptr.data(), h_indptr.size() * sizeof(int32_t),
                           cudaMemcpyHostToDevice),
                "copy indptr", error) &&
      CheckCuda(cudaMemcpy(buffers->last_page_len, h_last_page_len.data(),
                           h_last_page_len.size() * sizeof(int32_t), cudaMemcpyHostToDevice),
                "copy last_page_len", error);
  if (!ok) {
    FreeBuffers(buffers);
  }
  return ok;
}

inline void RunReference(const WorkloadOptions& opts, const DecodeConfig& cfg,
                         const std::vector<__half>& q, const std::vector<__half>& k,
                         const std::vector<__half>& v, const std::vector<int32_t>& indices,
                         const std::vector<int32_t>& indptr,
                         const std::vector<int32_t>& last_page_len, std::vector<float>* ref_out) {
  const int32_t head_dim = cfg.head_dim;
  const int32_t group_size = cfg.num_qo_heads / cfg.num_kv_heads;
  ref_out->assign(cfg.batch_size * cfg.num_qo_heads * head_dim, 0.0f);
  for (int32_t b = 0; b < cfg.batch_size; ++b) {
    const int32_t seq_len = (indptr[b + 1] - indptr[b] - 1) * opts.page_size + last_page_len[b];
    for (int32_t qo_head = 0; qo_head < cfg.num_qo_heads; ++qo_head) {
      const int32_t kv_head = qo_head / group_size;
      std::vector<float> q_vec(head_dim);
      for (int32_t d = 0; d < head_dim; ++d) {
        q_vec[d] = HalfToFloat(q[(b * cfg.num_qo_heads + qo_head) * head_dim + d]);
      }
      if (opts.use_rope) {
        std::vector<float> q_rope;
        ApplyLlamaRope(q_vec, seq_len - 1, cfg.rope_scale, cfg.rope_theta, &q_rope);
        q_vec = q_rope;
      }

      std::vector<float> logits(seq_len);
      float max_logit = -1.0e30f;
      for (int32_t t = 0; t < seq_len; ++t) {
        const int32_t page_slot = t / opts.page_size;
        const int32_t entry = t % opts.page_size;
        const int32_t page_idx = indices[indptr[b] + page_slot];
        const int64_t base =
            (((int64_t)page_idx * opts.page_size + entry) * cfg.num_kv_heads + kv_head) * head_dim;
        std::vector<float> k_vec(head_dim);
        for (int32_t d = 0; d < head_dim; ++d) {
          k_vec[d] = HalfToFloat(k[base + d]);
        }
        if (opts.use_rope) {
          std::vector<float> k_rope;
          ApplyLlamaRope(k_vec, t, cfg.rope_scale, cfg.rope_theta, &k_rope);
          k_vec = k_rope;
        }
        float score = 0.0f;
        for (int32_t d = 0; d < head_dim; ++d) {
          score += q_vec[d] * k_vec[d];
        }
        score *= cfg.sm_scale;
        logits[t] = score;
        max_logit = std::max(max_logit, score);
      }

      float denom = 0.0f;
      for (int32_t t = 0; t < seq_len; ++t) {
        logits[t] = std::exp(logits[t] - max_logit);
        denom += logits[t];
      }
      for (int32_t t = 0; t < seq_len; ++t) {
        logits[t] /= denom;
        const int32_t page_slot = t / opts.page_size;
        const int32_t entry = t % opts.page_size;
        const int32_t page_idx = indices[indptr[b] + page_slot];
        const int64_t base =
            (((int64_t)page_idx * opts.page_size + entry) * cfg.num_kv_heads + kv_head) * head_dim;
        for (int32_t d = 0; d < head_dim; ++d) {
          (*ref_out)[(b * cfg.num_qo_heads + qo_head) * head_dim + d] +=
              logits[t] * HalfToFloat(v[base + d]);
        }
      }
    }
  }
}

inline DecodeConfig ToDecodeConfig(const WorkloadOptions& opts, bool use_tensor_cores) {
  DecodeConfig cfg;
  cfg.batch_size = opts.batch_size;
  cfg.num_qo_heads = opts.num_qo_heads;
  cfg.num_kv_heads = opts.num_kv_heads;
  cfg.head_dim = opts.head_dim;
  cfg.page_size = opts.page_size;
  cfg.use_tensor_cores = use_tensor_cores;
  cfg.pos_encoding_mode = opts.use_rope ? PosEncodingMode::kRoPELlama : PosEncodingMode::kNone;
  cfg.sm_scale = opts.sm_scale;
  cfg.rope_scale = opts.rope_scale;
  cfg.rope_theta = opts.rope_theta;
  return cfg;
}

inline void ComputeAbsMetrics(const std::vector<__half>& out, const std::vector<float>& ref,
                              float* max_abs_err, float* mean_abs_err) {
  *max_abs_err = 0.0f;
  *mean_abs_err = 0.0f;
  for (size_t i = 0; i < out.size(); ++i) {
    const float abs_err = std::abs(HalfToFloat(out[i]) - ref[i]);
    *max_abs_err = std::max(*max_abs_err, abs_err);
    *mean_abs_err += abs_err;
  }
  *mean_abs_err /= static_cast<float>(out.size());
}

inline bool RunWorkload(const WorkloadOptions& options, WorkloadMetrics* metrics,
                        std::string* error) {
  WorkloadOptions opts = options;
  FinalizeWorkloadOptions(&opts);

  const bool run_cuda = opts.backend_mode == BackendMode::kCuda || opts.backend_mode == BackendMode::kBoth;
  const bool run_tensor = opts.backend_mode == BackendMode::kTensor || opts.backend_mode == BackendMode::kBoth;
  if (!run_cuda && !run_tensor) {
    *error = "no backend selected";
    return false;
  }
  if (opts.repeat <= 0) {
    *error = "repeat must be positive";
    return false;
  }

  DecodeConfig base_cfg = ToDecodeConfig(opts, /*use_tensor_cores=*/false);
  if (const char* validation_error = DescribeConfigValidationError(base_cfg)) {
    *error = std::string("invalid workload config: ") + validation_error;
    return false;
  }

  std::vector<__half> h_q, h_k, h_v;
  std::vector<int32_t> h_indices, h_indptr, h_last_page_len;
  FillWorkloadData(opts, base_cfg, &h_q, &h_k, &h_v, &h_indices, &h_indptr, &h_last_page_len);

  DeviceBuffers buffers;
  if (!UploadWorkloadData(opts, base_cfg, h_q, h_k, h_v, h_indices, h_indptr, h_last_page_len,
                          &buffers, error)) {
    return false;
  }

  DecodePlan plan;
  if (!CheckCuda(CreateDecodePlan(base_cfg, &plan), "CreateDecodePlan", error)) {
    FreeBuffers(&buffers);
    return false;
  }

  PagedKVCache kv;
  kv.k_data = buffers.k;
  kv.v_data = buffers.v;
  kv.indices = buffers.indices;
  kv.indptr = buffers.indptr;
  kv.last_page_len = buffers.last_page_len;

  cudaStream_t stream = nullptr;
  if (!CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate", error)) {
    DestroyDecodePlan(&plan);
    FreeBuffers(&buffers);
    return false;
  }

  std::vector<__half> h_out_cuda, h_out_tensor;
  const int64_t out_elems = int64_t(opts.batch_size) * opts.num_qo_heads * opts.head_dim;
  if (run_cuda) {
    DecodeConfig cfg = ToDecodeConfig(opts, false);
    for (int32_t i = 0; i < opts.repeat; ++i) {
      if (!CheckCuda(RunDecode(cfg, plan, kv, buffers.q, buffers.o_cuda, buffers.lse, stream),
                     "RunDecode(cuda)", error) ||
          !CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(cuda)", error)) {
        cudaStreamDestroy(stream);
        DestroyDecodePlan(&plan);
        FreeBuffers(&buffers);
        return false;
      }
    }
    h_out_cuda.resize(out_elems);
    if (!CheckCuda(cudaMemcpy(h_out_cuda.data(), buffers.o_cuda, out_elems * sizeof(__half),
                              cudaMemcpyDeviceToHost),
                   "copy output cuda", error)) {
      cudaStreamDestroy(stream);
      DestroyDecodePlan(&plan);
      FreeBuffers(&buffers);
      return false;
    }
    metrics->ran_cuda = true;
  }
  if (run_tensor) {
    DecodeConfig cfg = ToDecodeConfig(opts, true);
    for (int32_t i = 0; i < opts.repeat; ++i) {
      if (!CheckCuda(RunDecode(cfg, plan, kv, buffers.q, buffers.o_tensor, buffers.lse, stream),
                     "RunDecode(tensor)", error) ||
          !CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(tensor)", error)) {
        cudaStreamDestroy(stream);
        DestroyDecodePlan(&plan);
        FreeBuffers(&buffers);
        return false;
      }
    }
    h_out_tensor.resize(out_elems);
    if (!CheckCuda(cudaMemcpy(h_out_tensor.data(), buffers.o_tensor, out_elems * sizeof(__half),
                              cudaMemcpyDeviceToHost),
                   "copy output tensor", error)) {
      cudaStreamDestroy(stream);
      DestroyDecodePlan(&plan);
      FreeBuffers(&buffers);
      return false;
    }
    metrics->ran_tensor = true;
  }

  if (opts.validate_reference) {
    std::vector<float> ref_out;
    RunReference(opts, base_cfg, h_q, h_k, h_v, h_indices, h_indptr, h_last_page_len, &ref_out);
    if (run_cuda) {
      ComputeAbsMetrics(h_out_cuda, ref_out, &metrics->cuda_max_abs_err, &metrics->cuda_mean_abs_err);
      if (metrics->cuda_max_abs_err > opts.reference_max_abs_threshold ||
          metrics->cuda_mean_abs_err > opts.reference_mean_abs_threshold) {
        std::ostringstream oss;
        oss << "cuda backend exceeded reference thresholds: max_abs_err=" << metrics->cuda_max_abs_err
            << " mean_abs_err=" << metrics->cuda_mean_abs_err;
        *error = oss.str();
        cudaStreamDestroy(stream);
        DestroyDecodePlan(&plan);
        FreeBuffers(&buffers);
        return false;
      }
    }
    if (run_tensor) {
      ComputeAbsMetrics(h_out_tensor, ref_out, &metrics->tensor_max_abs_err,
                        &metrics->tensor_mean_abs_err);
      if (metrics->tensor_max_abs_err > opts.reference_max_abs_threshold ||
          metrics->tensor_mean_abs_err > opts.reference_mean_abs_threshold) {
        std::ostringstream oss;
        oss << "tensor backend exceeded reference thresholds: max_abs_err="
            << metrics->tensor_max_abs_err << " mean_abs_err=" << metrics->tensor_mean_abs_err;
        *error = oss.str();
        cudaStreamDestroy(stream);
        DestroyDecodePlan(&plan);
        FreeBuffers(&buffers);
        return false;
      }
    }
  }

  if (opts.validate_backends && run_cuda && run_tensor) {
    metrics->backend_max_abs_err = 0.0f;
    for (size_t i = 0; i < h_out_cuda.size(); ++i) {
      metrics->backend_max_abs_err =
          std::max(metrics->backend_max_abs_err,
                   std::abs(HalfToFloat(h_out_cuda[i]) - HalfToFloat(h_out_tensor[i])));
    }
    if (metrics->backend_max_abs_err > opts.backend_max_abs_threshold) {
      std::ostringstream oss;
      oss << "backend divergence exceeded threshold: backend_max_abs_err="
          << metrics->backend_max_abs_err;
      *error = oss.str();
      cudaStreamDestroy(stream);
      DestroyDecodePlan(&plan);
      FreeBuffers(&buffers);
      return false;
    }
  }

  cudaStreamDestroy(stream);
  DestroyDecodePlan(&plan);
  FreeBuffers(&buffers);
  return true;
}

inline void PrintWorkloadSummary(std::ostream& os, const WorkloadOptions& opts,
                                 const WorkloadMetrics& metrics) {
  os << "case=" << opts.name << " backend=" << BackendModeName(opts.backend_mode)
     << " batch=" << opts.batch_size << " num_qo_heads=" << opts.num_qo_heads
     << " num_kv_heads=" << opts.num_kv_heads << " kv_len=" << opts.kv_len
     << " page_size=" << opts.page_size << " head_dim=" << opts.head_dim
     << " rope=" << (opts.use_rope ? "llama" : "none") << " repeat=" << opts.repeat
     << " seed=" << opts.seed << "\n";
  if (metrics.ran_cuda) {
    os << "  cuda: max_abs_err=" << metrics.cuda_max_abs_err
       << " mean_abs_err=" << metrics.cuda_mean_abs_err << "\n";
  }
  if (metrics.ran_tensor) {
    os << "  tensor: max_abs_err=" << metrics.tensor_max_abs_err
       << " mean_abs_err=" << metrics.tensor_mean_abs_err << "\n";
  }
  if (metrics.ran_cuda && metrics.ran_tensor) {
    os << "  backend_max_abs_err=" << metrics.backend_max_abs_err << "\n";
  }
}

}  // namespace minimal_decode::testing

#endif  // MINIMAL_DECODE_TESTING_UTILS_H_
