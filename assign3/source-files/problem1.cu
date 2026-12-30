#define PREFIX_SUM_NO_MAIN
#include "cte-basic.cu"
#include "cte-opt.cu"
#include "uvm-basic.cu"
#include "uvm-opt.cu"

int main(int argc, char** argv) {
  const uint64_t size = parse_size(argc, argv);
  void* reserved = limit_gpu_memory();

  auto* h_input = new uint64_t[size];
  generate_random_input(h_input, size);
  auto* h_ref = new uint64_t[size];
  inclusive_prefix_sum(h_input, h_ref, size);
  cout << h_ref[size - 1] << "\n";

  auto* h_cte = new uint64_t[size];
  cout << "CTE basic: " << cte_sum_basic(h_input, h_cte, size) << " ms\n";
  check_result(h_ref, h_cte, size);

  uint64_t* um_in = nullptr;
  uint64_t* um_out = nullptr;
  cudaCheckError(cudaMallocManaged(&um_in, size * sizeof(uint64_t)));
  cudaCheckError(cudaMallocManaged(&um_out, size * sizeof(uint64_t)));
  std::copy_n(h_input, size, um_in);
  cout << "UVM basic: " << uvm_sum_basic(um_in, um_out, size) << " ms\n";
  check_result(h_ref, um_out, size);

  uint64_t* pin_in = nullptr;
  uint64_t* pin_out = nullptr;
  cudaCheckError(cudaMallocHost(&pin_in, size * sizeof(uint64_t)));
  cudaCheckError(cudaMallocHost(&pin_out, size * sizeof(uint64_t)));
  std::copy_n(h_input, size, pin_in);
  cout << "CTE optimized: " << cte_sum_opt(pin_in, pin_out, size) << " ms\n";
  check_result(h_ref, pin_out, size);

  run_uvm_variants(h_input, h_ref, um_in, um_out, size);

  cudaCheckError(cudaFreeHost(pin_in));
  cudaCheckError(cudaFreeHost(pin_out));

  cudaCheckError(cudaFree(um_in));
  cudaCheckError(cudaFree(um_out));
  delete[] h_cte;
  release_gpu_memory(reserved);
  delete[] h_input;
  delete[] h_ref;
  return EXIT_SUCCESS;
}
