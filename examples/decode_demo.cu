#include "minimal_decode/testing_utils.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

void PrintUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n";
  minimal_decode::testing::PrintCommonWorkloadUsage(std::cout);
  std::cout << "  --help\n";
}

}  // namespace

int main(int argc, char** argv) {
  minimal_decode::testing::WorkloadOptions opts;
  opts.name = "demo";

  for (int i = 1; i < argc; ++i) {
    const char* arg = argv[i];
    if (std::strcmp(arg, "--help") == 0) {
      PrintUsage(argv[0]);
      return 0;
    }
    std::string error;
    if (minimal_decode::testing::ParseCommonWorkloadArg(arg, &opts, &error)) {
      continue;
    }
    if (!error.empty()) {
      std::cerr << error << std::endl;
      return 1;
    }
    std::cerr << "Unknown argument: " << arg << std::endl;
    return 1;
  }

  minimal_decode::testing::FinalizeWorkloadOptions(&opts);
  minimal_decode::testing::WorkloadMetrics metrics;
  std::string error;
  if (!minimal_decode::testing::RunWorkload(opts, &metrics, &error)) {
    std::cerr << error << std::endl;
    return 2;
  }

  minimal_decode::testing::PrintWorkloadSummary(std::cout, opts, metrics);
  return 0;
}
