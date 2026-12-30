#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using std::cerr;
using std::cout;
using std::endl;

const uint32_t kBlockSize = 256;
const uint32_t kBuckets = 3000;
const uint32_t kMaxKeys = 100000;
const uint32_t kNull = 0;
const uint32_t kWarp = 32;
const uint32_t kSlab = 32;
const uint32_t kNext = 31;
const uint32_t kKeyMask = 0x15555555;
const uint32_t kMask = 0xFFFFFFFF;
const uint64_t kHashA = 2654435761ULL;
const uint64_t kHashB = 40503ULL;
const uint64_t kPrime = 4294967291ULL;

#define cudaCheckError(ans)                                                    \
  {                                                                            \
    gpuAssert((ans), __FILE__, __LINE__);                                      \
  }
inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

struct Node {
  uint32_t key;
  uint32_t value;
  uint32_t next;
};

struct ListTable {
  Node* nodes;
  uint32_t* used;
  uint32_t cap;
};

struct SlabTable {
  uint32_t* slabs;
  uint32_t* used;
  uint32_t cap;
};

struct Entry {
  uint32_t bucket;
  uint32_t key;
  uint32_t value;
};

__host__ __device__ inline uint32_t bucket_of(uint32_t key) {
  return static_cast<uint32_t>((kHashA * key + kHashB) % kPrime) % kBuckets;
}

__global__ void list_insert(Node* nodes, uint32_t* used, const uint32_t* pairs,
                            uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n)
    return;
  const uint32_t key = pairs[2 * tid];
  const uint32_t value = pairs[2 * tid + 1];
  if (key == 0)
    return;

  volatile Node* vn = nodes;
  uint32_t cur = bucket_of(key);
  uint32_t spare = kNull;
  while (true) {
    const uint32_t k = vn[cur].key;
    if (k == key) {
      atomicExch(&nodes[cur].value, value);
      return;
    }
    if (k == 0) {
      const uint32_t old = atomicCAS(&nodes[cur].key, 0, key);
      if (old == 0 || old == key) {
        atomicExch(&nodes[cur].value, value);
        return;
      }
    }
    uint32_t next = vn[cur].next;
    if (next == kNull) {
      if (spare == kNull) {
        spare = atomicAdd(used, 1);
        nodes[spare].key = key;
        nodes[spare].value = value;
        nodes[spare].next = kNull;
        __threadfence();
      }
      const uint32_t old = atomicCAS(&nodes[cur].next, kNull, spare);
      if (old == kNull)
        return;
      next = old;
    }
    cur = next;
  }
}

__global__ void list_search(const Node* nodes, const uint32_t* keys,
                            uint32_t* out, uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n)
    return;
  const uint32_t key = keys[tid];
  uint32_t value = 0;
  if (key != 0) {
    uint32_t cur = bucket_of(key);
    while (true) {
      const Node node = nodes[cur];
      if (node.key == key) {
        value = node.value;
        break;
      }
      if (node.next == kNull)
        break;
      cur = node.next;
    }
  }
  out[tid] = value;
}

__global__ void slab_insert(uint32_t* slabs, uint32_t* used,
                            const uint32_t* pairs, uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t lane = threadIdx.x % kWarp;
  uint32_t key = 0;
  uint32_t value = 0;
  if (tid < n) {
    key = pairs[2 * tid];
    value = pairs[2 * tid + 1];
  }
  bool todo = key != 0;

  volatile uint32_t* vs = slabs;
  uint32_t spare = kNull;
  uint32_t last = kWarp;
  uint32_t cur = 0;
  uint32_t left = __ballot_sync(kMask, todo);
  while (left) {
    const uint32_t src = __ffs(left) - 1;
    const uint32_t k = __shfl_sync(kMask, key, src);
    const uint32_t v = __shfl_sync(kMask, value, src);
    if (src != last) {
      cur = bucket_of(k);
      last = src;
    }
    const uint32_t w = vs[cur * kSlab + lane];
    const uint32_t match = __ballot_sync(kMask, w == k) & kKeyMask;
    if (match) {
      const uint32_t pos = __ffs(match) - 1;
      if (lane == src) {
        atomicExch(&slabs[cur * kSlab + pos + 1], v);
        todo = false;
      }
    } else {
      const uint32_t open_slots = __ballot_sync(kMask, w == 0) & kKeyMask;
      if (open_slots) {
        const uint32_t pos = __ffs(open_slots) - 1;
        if (lane == src) {
          auto* addr =
              reinterpret_cast<unsigned long long*>(&slabs[cur * kSlab + pos]);
          const unsigned long long pair =
              (static_cast<unsigned long long>(v) << 32) | k;
          if (atomicCAS(addr, 0ULL, pair) == 0ULL)
            todo = false;
        }
      } else {
        const uint32_t next = __shfl_sync(kMask, w, kNext);
        if (next != kNull) {
          cur = next;
        } else if (lane == src) {
          if (spare == kNull)
            spare = atomicAdd(used, 1);
          if (atomicCAS(&slabs[cur * kSlab + kNext], kNull, spare) == kNull)
            spare = kNull;
        }
      }
    }
    left = __ballot_sync(kMask, todo);
  }
}

__global__ void slab_search(const uint32_t* slabs, const uint32_t* keys,
                            uint32_t* out, uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t lane = threadIdx.x % kWarp;
  const uint32_t key = tid < n ? keys[tid] : 0;
  uint32_t value = 0;
  bool todo = key != 0;

  uint32_t last = kWarp;
  uint32_t cur = 0;
  uint32_t left = __ballot_sync(kMask, todo);
  while (left) {
    const uint32_t src = __ffs(left) - 1;
    const uint32_t k = __shfl_sync(kMask, key, src);
    if (src != last) {
      cur = bucket_of(k);
      last = src;
    }
    const uint32_t w = slabs[cur * kSlab + lane];
    const uint32_t match = __ballot_sync(kMask, w == k) & kKeyMask;
    if (match) {
      const uint32_t pos = __ffs(match) - 1;
      const uint32_t v = __shfl_sync(kMask, w, pos + 1);
      if (lane == src) {
        value = v;
        todo = false;
      }
    } else {
      const uint32_t next = __shfl_sync(kMask, w, kNext);
      if (next != kNull)
        cur = next;
      else if (lane == src)
        todo = false;
    }
    left = __ballot_sync(kMask, todo);
  }
  if (tid < n)
    out[tid] = value;
}

__host__ uint32_t num_blocks(uint32_t n) {
  return (n + kBlockSize - 1) / kBlockSize;
}

__host__ uint32_t get_used(const uint32_t* d_used) {
  uint32_t used = 0;
  cudaCheckError(
      cudaMemcpy(&used, d_used, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  return used;
}

__host__ ListTable list_create() {
  ListTable t;
  t.cap = 2 * kBuckets;
  cudaCheckError(cudaMalloc(&t.nodes, t.cap * sizeof(Node)));
  cudaCheckError(cudaMemset(t.nodes, 0, t.cap * sizeof(Node)));
  cudaCheckError(cudaMalloc(&t.used, sizeof(uint32_t)));
  cudaCheckError(
      cudaMemcpy(t.used, &kBuckets, sizeof(uint32_t), cudaMemcpyHostToDevice));
  return t;
}

__host__ void list_reserve(ListTable& t, uint32_t extra) {
  const uint32_t used = get_used(t.used);
  if (used + extra <= t.cap)
    return;
  const uint32_t cap = std::max(2 * t.cap, used + extra);
  Node* nodes = nullptr;
  cudaCheckError(cudaMalloc(&nodes, cap * sizeof(Node)));
  cudaCheckError(cudaMemset(nodes, 0, cap * sizeof(Node)));
  cudaCheckError(cudaMemcpy(nodes, t.nodes, used * sizeof(Node),
                            cudaMemcpyDeviceToDevice));
  cudaCheckError(cudaFree(t.nodes));
  t.nodes = nodes;
  t.cap = cap;
}

__host__ void list_destroy(ListTable& t) {
  cudaCheckError(cudaFree(t.nodes));
  cudaCheckError(cudaFree(t.used));
}

__host__ SlabTable slab_create() {
  SlabTable t;
  t.cap = 2 * kBuckets;
  cudaCheckError(cudaMalloc(&t.slabs, t.cap * kSlab * sizeof(uint32_t)));
  cudaCheckError(cudaMemset(t.slabs, 0, t.cap * kSlab * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&t.used, sizeof(uint32_t)));
  cudaCheckError(
      cudaMemcpy(t.used, &kBuckets, sizeof(uint32_t), cudaMemcpyHostToDevice));
  return t;
}

__host__ void slab_reserve(SlabTable& t, uint32_t extra) {
  const uint32_t used = get_used(t.used);
  const uint32_t need = used + extra + extra / 15 + kBuckets;
  if (need <= t.cap)
    return;
  const uint32_t cap = std::max(2 * t.cap, need);
  const size_t sz = kSlab * sizeof(uint32_t);
  uint32_t* slabs = nullptr;
  cudaCheckError(cudaMalloc(&slabs, cap * sz));
  cudaCheckError(cudaMemset(slabs, 0, cap * sz));
  cudaCheckError(
      cudaMemcpy(slabs, t.slabs, used * sz, cudaMemcpyDeviceToDevice));
  cudaCheckError(cudaFree(t.slabs));
  t.slabs = slabs;
  t.cap = cap;
}

__host__ void slab_destroy(SlabTable& t) {
  cudaCheckError(cudaFree(t.slabs));
  cudaCheckError(cudaFree(t.used));
}

__host__ float elapsed_ms(cudaEvent_t start, cudaEvent_t stop) {
  cudaCheckError(cudaEventRecord(stop));
  cudaCheckError(cudaEventSynchronize(stop));
  cudaCheckError(cudaGetLastError());
  float ms = 0.0f;
  cudaCheckError(cudaEventElapsedTime(&ms, start, stop));
  return ms;
}

__host__ float insert_host(ListTable& t, const std::vector<uint32_t>& pairs) {
  const uint32_t n = pairs.size() / 2;
  list_reserve(t, n);
  uint32_t* d_pairs = nullptr;
  cudaCheckError(cudaMalloc(&d_pairs, pairs.size() * sizeof(uint32_t)));
  cudaCheckError(cudaMemcpy(d_pairs, pairs.data(),
                            pairs.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaEvent_t start, stop;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&stop));
  cudaCheckError(cudaEventRecord(start));
  list_insert<<<num_blocks(n), kBlockSize>>>(t.nodes, t.used, d_pairs, n);
  const float ms = elapsed_ms(start, stop);
  cudaCheckError(cudaEventDestroy(start));
  cudaCheckError(cudaEventDestroy(stop));
  cudaCheckError(cudaFree(d_pairs));
  return ms;
}

__host__ float search_host(const ListTable& t,
                           const std::vector<uint32_t>& keys,
                           std::vector<uint32_t>& out) {
  const uint32_t n = keys.size();
  out.assign(n, 0);
  uint32_t* d_keys = nullptr;
  uint32_t* d_out = nullptr;
  cudaCheckError(cudaMalloc(&d_keys, n * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&d_out, n * sizeof(uint32_t)));
  cudaCheckError(cudaMemcpy(d_keys, keys.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaEvent_t start, stop;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&stop));
  cudaCheckError(cudaEventRecord(start));
  list_search<<<num_blocks(n), kBlockSize>>>(t.nodes, d_keys, d_out, n);
  const float ms = elapsed_ms(start, stop);
  cudaCheckError(cudaMemcpy(out.data(), d_out, n * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
  cudaCheckError(cudaEventDestroy(start));
  cudaCheckError(cudaEventDestroy(stop));
  cudaCheckError(cudaFree(d_keys));
  cudaCheckError(cudaFree(d_out));
  return ms;
}

__host__ float insert_host(SlabTable& t, const std::vector<uint32_t>& pairs) {
  const uint32_t n = pairs.size() / 2;
  slab_reserve(t, n);
  uint32_t* d_pairs = nullptr;
  cudaCheckError(cudaMalloc(&d_pairs, pairs.size() * sizeof(uint32_t)));
  cudaCheckError(cudaMemcpy(d_pairs, pairs.data(),
                            pairs.size() * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaEvent_t start, stop;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&stop));
  cudaCheckError(cudaEventRecord(start));
  slab_insert<<<num_blocks(n), kBlockSize>>>(t.slabs, t.used, d_pairs, n);
  const float ms = elapsed_ms(start, stop);
  cudaCheckError(cudaEventDestroy(start));
  cudaCheckError(cudaEventDestroy(stop));
  cudaCheckError(cudaFree(d_pairs));
  return ms;
}

__host__ float search_host(const SlabTable& t,
                           const std::vector<uint32_t>& keys,
                           std::vector<uint32_t>& out) {
  const uint32_t n = keys.size();
  out.assign(n, 0);
  uint32_t* d_keys = nullptr;
  uint32_t* d_out = nullptr;
  cudaCheckError(cudaMalloc(&d_keys, n * sizeof(uint32_t)));
  cudaCheckError(cudaMalloc(&d_out, n * sizeof(uint32_t)));
  cudaCheckError(cudaMemcpy(d_keys, keys.data(), n * sizeof(uint32_t),
                            cudaMemcpyHostToDevice));
  cudaEvent_t start, stop;
  cudaCheckError(cudaEventCreate(&start));
  cudaCheckError(cudaEventCreate(&stop));
  cudaCheckError(cudaEventRecord(start));
  slab_search<<<num_blocks(n), kBlockSize>>>(t.slabs, d_keys, d_out, n);
  const float ms = elapsed_ms(start, stop);
  cudaCheckError(cudaMemcpy(out.data(), d_out, n * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
  cudaCheckError(cudaEventDestroy(start));
  cudaCheckError(cudaEventDestroy(stop));
  cudaCheckError(cudaFree(d_keys));
  cudaCheckError(cudaFree(d_out));
  return ms;
}

__host__ std::vector<Entry> collect(const ListTable& t) {
  const uint32_t used = get_used(t.used);
  std::vector<Node> nodes(used);
  cudaCheckError(cudaMemcpy(nodes.data(), t.nodes, used * sizeof(Node),
                            cudaMemcpyDeviceToHost));
  std::vector<Entry> items;
  for (uint32_t b = 0; b < kBuckets; b++) {
    for (uint32_t cur = b;; cur = nodes[cur].next) {
      if (nodes[cur].key != 0)
        items.push_back({b, nodes[cur].key, nodes[cur].value});
      if (nodes[cur].next == kNull)
        break;
    }
  }
  return items;
}

__host__ std::vector<Entry> collect(const SlabTable& t) {
  const uint32_t used = get_used(t.used);
  std::vector<uint32_t> slabs(static_cast<size_t>(used) * kSlab);
  cudaCheckError(cudaMemcpy(slabs.data(), t.slabs,
                            slabs.size() * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost));
  std::vector<Entry> items;
  for (uint32_t b = 0; b < kBuckets; b++) {
    for (uint32_t cur = b;; cur = slabs[cur * kSlab + kNext]) {
      const uint32_t* slab = &slabs[cur * kSlab];
      for (uint32_t i = 0; i < kNext - 1; i += 2) {
        if (slab[i] != 0)
          items.push_back({b, slab[i], slab[i + 1]});
      }
      if (slab[kNext] == kNull)
        break;
    }
  }
  return items;
}

__host__ bool check_result(const std::unordered_map<uint32_t, uint32_t>& ref,
                           const std::vector<Entry>& items,
                           const std::vector<uint32_t>& keys,
                           const std::vector<uint32_t>& out) {
  bool ok = true;
  if (items.size() != ref.size()) {
    cout << "Table has " << items.size() << " entries, expected " << ref.size()
         << "\n";
    ok = false;
  }
  std::unordered_map<uint32_t, uint32_t> seen;
  for (const Entry& e : items) {
    auto it = ref.find(e.key);
    if (it == ref.end() || it->second != e.value ||
        bucket_of(e.key) != e.bucket || !seen.emplace(e.key, e.value).second) {
      cout << "Bad entry in bucket " << e.bucket << ": " << e.key << " -> "
           << e.value << "\n";
      ok = false;
      break;
    }
  }
  for (size_t i = 0; i < keys.size(); i++) {
    auto it = ref.find(keys[i]);
    const uint32_t want = it == ref.end() ? 0 : it->second;
    if (out[i] != want) {
      cout << "Search mismatch for key " << keys[i] << ": got " << out[i]
           << ", expected " << want << "\n";
      ok = false;
      break;
    }
  }
  if (ok)
    cout << "No differences found between the GPU table and "
            "std::unordered_map\n";
  return ok;
}

__host__ std::vector<uint32_t> load_trace(const std::string& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    cerr << "Cannot open " << path << endl;
    exit(EXIT_FAILURE);
  }
  const size_t bytes = in.tellg();
  in.seekg(0);
  std::vector<uint32_t> data(bytes / sizeof(uint32_t));
  in.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(uint32_t));
  return data;
}

template <typename Table>
__host__ bool run(const char* name, Table& table,
                  const std::vector<uint32_t>& ins,
                  const std::vector<uint32_t>& qry,
                  const std::unordered_map<uint32_t, uint32_t>& ref) {
  std::vector<uint32_t> out;
  const float ins_ms = insert_host(table, ins);
  const float srch_ms = search_host(table, qry, out);
  const uint64_t hits =
      std::count_if(out.begin(), out.end(), [](uint32_t v) { return v != 0; });
  cout << name << " insert: " << ins_ms << " ms\n";
  cout << name << " search: " << srch_ms << " ms (" << hits << " hits)\n";
  const bool ok = check_result(ref, collect(table), qry, out);
  cout << name << " memory: " << get_used(table.used) << " of " << table.cap
       << " nodes used\n";
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    cerr << "Usage: " << argv[0] << " <insert trace> <search trace>\n";
    return EXIT_FAILURE;
  }
  std::vector<uint32_t> ins = load_trace(argv[1]);
  std::vector<uint32_t> qry = load_trace(argv[2]);
  ins.resize(ins.size() & ~static_cast<size_t>(1));
  if (ins.size() / 2 > kMaxKeys || qry.size() > kMaxKeys) {
    cerr << "Traces are limited to " << kMaxKeys << " operations\n";
    return EXIT_FAILURE;
  }
  cout << "Inserts: " << ins.size() / 2 << ", searches: " << qry.size()
       << ", buckets: " << kBuckets << "\n";

  std::unordered_map<uint32_t, uint32_t> ref;
  for (size_t i = 0; i < ins.size(); i += 2) {
    if (ins[i] != 0)
      ref[ins[i]] = ins[i + 1];
  }

  cudaCheckError(cudaFree(nullptr));

  ListTable list = list_create();
  const bool ok1 = run("Linked list", list, ins, qry, ref);
  list_destroy(list);

  SlabTable slab = slab_create();
  const bool ok2 = run("Slab list", slab, ins, qry, ref);
  slab_destroy(slab);

  return ok1 && ok2 ? EXIT_SUCCESS : EXIT_FAILURE;
}
