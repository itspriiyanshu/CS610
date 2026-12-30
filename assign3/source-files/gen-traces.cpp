#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 5) {
    std::cerr << "Usage: " << argv[0]
              << " <num inserts> <num searches> <hit ratio> <output prefix> "
                 "[seed]\n";
    return EXIT_FAILURE;
  }
  const uint32_t n_ins = std::strtoul(argv[1], nullptr, 10);
  const uint32_t n_qry = std::strtoul(argv[2], nullptr, 10);
  const double ratio = std::strtod(argv[3], nullptr);
  const std::string prefix = argv[4];
  const uint32_t seed = argc > 5 ? std::strtoul(argv[5], nullptr, 10) : 42;

  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint32_t> dist(1, UINT32_MAX);
  std::bernoulli_distribution hit(ratio);

  std::unordered_set<uint32_t> seen;
  std::vector<uint32_t> keys;
  std::vector<uint32_t> ins;
  while (keys.size() < n_ins) {
    const uint32_t key = dist(rng);
    if (!seen.insert(key).second)
      continue;
    keys.push_back(key);
    ins.push_back(key);
    ins.push_back(dist(rng));
  }

  std::vector<uint32_t> qry;
  std::uniform_int_distribution<size_t> pick(0, keys.empty() ? 0
                                                             : keys.size() - 1);
  while (qry.size() < n_qry) {
    if (!keys.empty() && hit(rng)) {
      qry.push_back(keys[pick(rng)]);
    } else {
      const uint32_t key = dist(rng);
      if (seen.count(key) == 0)
        qry.push_back(key);
    }
  }

  std::ofstream f1(prefix + "-insert.bin", std::ios::binary);
  f1.write(reinterpret_cast<const char*>(ins.data()),
           ins.size() * sizeof(uint32_t));
  std::ofstream f2(prefix + "-search.bin", std::ios::binary);
  f2.write(reinterpret_cast<const char*>(qry.data()),
           qry.size() * sizeof(uint32_t));
  std::cout << "Wrote " << n_ins << " pairs to " << prefix << "-insert.bin and "
            << n_qry << " keys to " << prefix << "-search.bin\n";
  return EXIT_SUCCESS;
}
