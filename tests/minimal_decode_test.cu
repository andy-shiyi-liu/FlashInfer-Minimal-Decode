#include "minimal_decode/testing_utils.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct BuiltinCase {
  const char* name;
  int32_t batch_size;
  int32_t num_qo_heads;
  int32_t num_kv_heads;
  int32_t kv_len;
  int32_t page_size;
  bool use_rope;
};

struct TestProgramOptions {
  std::string mode = "suite";
  std::string case_name;
  bool list_cases = false;
  minimal_decode::testing::WorkloadOptions workload;
  std::vector<std::string> workload_args;
};

const BuiltinCase kBuiltinCases[] = {
    {"basic_page1", 1, 4, 4, 64, 1, false},
    {"basic_page16", 4, 16, 4, 128, 16, false},
    {"gqa8_longer", 4, 32, 4, 511, 16, false},
    {"rope_page16", 4, 16, 4, 128, 16, true},
};

void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --mode=suite|case|single\n"
            << "  --case=<builtin-case-name>\n"
            << "  --list-cases=1\n"
            << "  --help\n";
  minimal_decode::testing::PrintCommonWorkloadUsage(std::cout);
}

void Require(bool cond, const std::string& what) {
  if (!cond) {
    std::cerr << "FAILED: " << what << std::endl;
    std::exit(2);
  }
}

void ValidateConfigFailures() {
  {
    minimal_decode::DecodeConfig cfg;
    Require(minimal_decode::DescribeConfigValidationError(cfg) != nullptr,
            "empty config should be rejected");
    minimal_decode::DecodePlan plan;
    Require(minimal_decode::CreateDecodePlan(cfg, &plan) == cudaErrorInvalidValue,
            "CreateDecodePlan should reject empty config");
  }
  {
    minimal_decode::DecodeConfig cfg;
    cfg.batch_size = 1;
    cfg.num_qo_heads = 6;
    cfg.num_kv_heads = 4;
    cfg.page_size = 16;
    cfg.head_dim = 128;
    Require(minimal_decode::DescribeConfigValidationError(cfg) != nullptr,
            "invalid group size should be rejected");
  }
  {
    minimal_decode::DecodeConfig cfg;
    cfg.batch_size = 1;
    cfg.num_qo_heads = 8;
    cfg.num_kv_heads = 4;
    cfg.page_size = 16;
    cfg.head_dim = 64;
    Require(minimal_decode::DescribeConfigValidationError(cfg) != nullptr,
            "head_dim!=128 should be rejected");
  }
}

minimal_decode::testing::WorkloadOptions ToWorkloadOptions(const BuiltinCase& tc) {
  minimal_decode::testing::WorkloadOptions opts;
  opts.name = tc.name;
  opts.batch_size = tc.batch_size;
  opts.num_qo_heads = tc.num_qo_heads;
  opts.num_kv_heads = tc.num_kv_heads;
  opts.kv_len = tc.kv_len;
  opts.page_size = tc.page_size;
  opts.use_rope = tc.use_rope;
  opts.backend_mode = minimal_decode::testing::BackendMode::kBoth;
  opts.validate_reference = true;
  opts.validate_backends = true;
  opts.validate_reference_explicit = true;
  opts.validate_backends_explicit = true;
  return opts;
}

bool ParseArgs(int argc, char** argv, TestProgramOptions* opts) {
  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "--help") == 0) {
      PrintUsage(argv[0]);
      std::exit(0);
    }
    if (minimal_decode::testing::ParseStringFlag(arg, "--mode", &opts->mode) ||
        minimal_decode::testing::ParseStringFlag(arg, "--case", &opts->case_name) ||
        minimal_decode::testing::ParseBoolFlag(arg, "--list-cases", &opts->list_cases)) {
      continue;
    }
    std::string error;
    if (minimal_decode::testing::ParseCommonWorkloadArg(arg, &opts->workload, &error)) {
      opts->workload_args.push_back(arg);
      continue;
    }
    if (!error.empty()) {
      std::cerr << error << std::endl;
      return false;
    }
    std::cerr << "Unknown argument: " << arg << std::endl;
    return false;
  }
  return true;
}

const BuiltinCase* FindBuiltinCase(const std::string& name) {
  for (const auto& tc : kBuiltinCases) {
    if (name == tc.name) {
      return &tc;
    }
  }
  return nullptr;
}

bool IsBuiltinWorkloadOverrideArg(const std::string& arg) {
  return arg.rfind("--batch-size=", 0) == 0 || arg.rfind("--num-qo-heads=", 0) == 0 ||
         arg.rfind("--num-kv-heads=", 0) == 0 || arg.rfind("--kv-len=", 0) == 0 ||
         arg.rfind("--page-size=", 0) == 0 || arg.rfind("--head-dim=", 0) == 0 ||
         arg.rfind("--rope=", 0) == 0 || arg.rfind("--sm-scale=", 0) == 0 ||
         arg.rfind("--rope-scale=", 0) == 0 || arg.rfind("--rope-theta=", 0) == 0;
}

bool ValidateModeSemantics(const TestProgramOptions& opts, std::string* error) {
  if (opts.mode == "suite") {
    if (!opts.case_name.empty()) {
      *error = "--case is only valid with --mode=case";
      return false;
    }
    for (const auto& arg : opts.workload_args) {
      if (IsBuiltinWorkloadOverrideArg(arg)) {
        *error = "builtin suite mode does not accept workload-shape overrides: " + arg;
        return false;
      }
    }
    return true;
  }
  if (opts.mode == "case") {
    if (opts.case_name.empty()) {
      *error = "--mode=case requires --case=<builtin-case-name>";
      return false;
    }
    if (FindBuiltinCase(opts.case_name) == nullptr) {
      *error = "unknown builtin case: " + opts.case_name;
      return false;
    }
    for (const auto& arg : opts.workload_args) {
      if (IsBuiltinWorkloadOverrideArg(arg)) {
        *error = "builtin case mode does not accept workload-shape overrides: " + arg;
        return false;
      }
    }
    return true;
  }
  if (opts.mode == "single") {
    if (!opts.case_name.empty()) {
      *error = "--case is not valid with --mode=single";
      return false;
    }
    return true;
  }
  *error = "Unsupported mode: " + opts.mode;
  return false;
}

int RunBuiltinCase(const BuiltinCase& tc,
                   const minimal_decode::testing::WorkloadOptions& template_opts,
                   bool print_pass_banner) {
  auto opts = ToWorkloadOptions(tc);
  opts.backend_mode = template_opts.backend_mode;
  opts.repeat = template_opts.repeat;
  opts.seed = template_opts.seed;
  opts.validate_reference = template_opts.validate_reference;
  opts.validate_backends = template_opts.validate_backends;
  opts.validate_reference_explicit = template_opts.validate_reference_explicit;
  opts.validate_backends_explicit = template_opts.validate_backends_explicit;
  opts.reference_max_abs_threshold = template_opts.reference_max_abs_threshold;
  opts.reference_mean_abs_threshold = template_opts.reference_mean_abs_threshold;
  opts.backend_max_abs_threshold = template_opts.backend_max_abs_threshold;
  opts.verbose = template_opts.verbose;
  minimal_decode::testing::FinalizeWorkloadOptions(&opts);

  minimal_decode::testing::WorkloadMetrics metrics;
  std::string error;
  if (!minimal_decode::testing::RunWorkload(opts, &metrics, &error)) {
    std::cerr << "FAILED " << tc.name << ": " << error << std::endl;
    return 2;
  }
  if (print_pass_banner) {
    std::cout << "PASS " << tc.name << " backend_max_abs_err=" << metrics.backend_max_abs_err
              << std::endl;
  } else {
    minimal_decode::testing::PrintWorkloadSummary(std::cout, opts, metrics);
  }
  return 0;
}

int RunSingle(minimal_decode::testing::WorkloadOptions opts) {
  if (opts.name.empty()) {
    opts.name = "single";
  }
  minimal_decode::testing::FinalizeWorkloadOptions(&opts);
  minimal_decode::testing::WorkloadMetrics metrics;
  std::string error;
  if (!minimal_decode::testing::RunWorkload(opts, &metrics, &error)) {
    std::cerr << "FAILED " << opts.name << ": " << error << std::endl;
    return 2;
  }
  minimal_decode::testing::PrintWorkloadSummary(std::cout, opts, metrics);
  return 0;
}

int RunSuite(const TestProgramOptions& program_opts) {
  ValidateConfigFailures();
  for (const auto& tc : kBuiltinCases) {
    int rc = RunBuiltinCase(tc, program_opts.workload, /*print_pass_banner=*/true);
    if (rc != 0) {
      return rc;
    }
  }
  std::cout << "All minimal-decode tests passed." << std::endl;
  return 0;
}

int RunCase(const TestProgramOptions& program_opts) {
  const BuiltinCase* tc = FindBuiltinCase(program_opts.case_name);
  if (tc == nullptr) {
    std::cerr << "unknown builtin case: " << program_opts.case_name << std::endl;
    return 1;
  }
  return RunBuiltinCase(*tc, program_opts.workload, /*print_pass_banner=*/false);
}

}  // namespace

int main(int argc, char** argv) {
  TestProgramOptions opts;
  opts.workload.name = "single";
  opts.workload.backend_mode = minimal_decode::testing::BackendMode::kBoth;
  if (!ParseArgs(argc, argv, &opts)) {
    return 1;
  }
  std::string mode_error;
  if (!ValidateModeSemantics(opts, &mode_error)) {
    std::cerr << mode_error << std::endl;
    return 1;
  }

  if (opts.list_cases) {
    for (const auto& tc : kBuiltinCases) {
      std::cout << tc.name << std::endl;
    }
    return 0;
  }

  if (opts.mode == "single") {
    return RunSingle(opts.workload);
  }
  if (opts.mode == "suite") {
    return RunSuite(opts);
  }
  if (opts.mode == "case") {
    return RunCase(opts);
  }

  std::cerr << "Unsupported mode: " << opts.mode << std::endl;
  return 1;
}
