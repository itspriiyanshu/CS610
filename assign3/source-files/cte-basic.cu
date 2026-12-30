#include "prefix-sum.cuh"

__host__ double cte_sum_basic(const uint64_t* h_input, uint64_t* h_output,
                              const uint64_t size) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  cudaCheckError(cudaMemGetInfo(&free_bytes, &total_bytes));
  const uint64_t batch_size =
      std::min<uint64_t>(size, free_bytes / (2 * sizeof(uint64_t)));

  uint64_t* d_data = nullptr;
  uint64_t* d_block_sums = nullptr;
  cudaCheckError(cudaMalloc(&d_data, batch_size * sizeof(uint64_t)));
  cudaCheckError(
      cudaMalloc(&d_block_sums, num_blocks(batch_size) * sizeof(uint64_t)));

  HRTimer start = HR::now();
  uint64_t carry = 0;
  for (uint64_t offset = 0; offset < size; offset += batch_size) {
    const uint64_t len = std::min(batch_size, size - offset);
    cudaCheckError(cudaMemcpy(d_data, h_input + offset, len * sizeof(uint64_t),
                              cudaMemcpyHostToDevice));
    inclusive_scan_on_device(d_data, d_data, len, d_block_sums, carry);
    cudaCheckError(cudaMemcpy(h_output + offset, d_data, len * sizeof(uint64_t),
                              cudaMemcpyDeviceToHost));
    carry = h_output[offset + len - 1];
  }
  HRTimer stop = HR::now();

  cudaCheckError(cudaFree(d_data));
  cudaCheckError(cudaFree(d_block_sums));
  return duration_cast<microseconds>(stop - start).count() / 1000.0;
}

#ifndef PREFIX_SUM_NO_MAIN
int main(int argc, char** argv) {
  const uint64_t size = parse_size(argc, argv);
  void* reserved = limit_gpu_memory();

  auto* h_input = new uint64_t[size];
  generate_random_input(h_input, size);
  auto* h_ref = new uint64_t[size];
  inclusive_prefix_sum(h_input, h_ref, size);
  cout << h_ref[size - 1] << "\n";

  auto* h_output = new uint64_t[size];
  cout << "CTE basic: " << cte_sum_basic(h_input, h_output, size) << " ms\n";
  check_result(h_ref, h_output, size);

  delete[] h_output;
  release_gpu_memory(reserved);
  delete[] h_input;
  delete[] h_ref;
  return EXIT_SUCCESS;
}
#endif
