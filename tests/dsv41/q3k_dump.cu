// Strata. Writes random ggml Q3_K superblocks and q3k_value()'s result for every value (the GPU decode of the Engram reader),
// for tests/dsv41/q3k_check.py to compare with llama.cpp's gguf-py dequantiser.   q3k_dump OUTDIR [N blocks]
#include "../../src/dsv41/ds4_q3k.cuh"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

__global__ void run(const uint8_t* blocks, float* out, int nb) {
    const int b = blockIdx.x;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) out[(size_t) b * 256 + i] = strata::ds4::q3k_value(blocks + (size_t) b * strata::ds4::kQ3kBytes, i);
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const int nb = argc > 2 ? std::atoi(argv[2]) : 4096;
    std::mt19937 rng(7);
    std::vector<uint8_t> blocks((size_t) nb * strata::ds4::kQ3kBytes);
    for (auto& v : blocks) v = (uint8_t) rng();
    for (int b = 0; b < nb; ++b) {   // d: a finite half (sign, a mid exponent, any mantissa)
        const uint16_t d = (uint16_t) ((rng() & 0x8000u) | (0x2000u + (rng() % 0x1800u)));
        blocks[(size_t) b * strata::ds4::kQ3kBytes + 108] = (uint8_t) (d & 0xff);
        blocks[(size_t) b * strata::ds4::kQ3kBytes + 109] = (uint8_t) (d >> 8);
    }
    uint8_t* db; float* dout;
    cudaMalloc(&db, blocks.size()); cudaMalloc(&dout, (size_t) nb * 256 * 4);
    cudaMemcpy(db, blocks.data(), blocks.size(), cudaMemcpyHostToDevice);
    run<<<nb, 128>>>(db, dout, nb);
    std::vector<float> out((size_t) nb * 256);
    if (cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("cuda error\n"); return 2; }
    FILE* f = std::fopen((dir + "/q3k_blocks.bin").c_str(), "wb"); std::fwrite(blocks.data(), 1, blocks.size(), f); std::fclose(f);
    f = std::fopen((dir + "/q3k_gpu.f32").c_str(), "wb"); std::fwrite(out.data(), 4, out.size(), f); std::fclose(f);
    std::printf("wrote %d blocks\n", nb);
    return 0;
}
