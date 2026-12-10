#include <iostream>
#include <cuda_runtime.h>
#include <cmath>

int main() {
    int dev_count;
    cudaGetDeviceCount(&dev_count);
    if (dev_count == 0) {
        std::cout << "No CUDA devices found.\n";
        return -1;
    }

    cudaDeviceProp dev_prop;
    // Querying device 0 (default GPU)
    cudaGetDeviceProperties(&dev_prop, 0);

    // Dynamic Execution Parameters Calculation
    int max_threads = dev_prop.maxThreadsPerBlock;
    int optimal_tile_width = std::floor(std::sqrt(max_threads));

    // Safety check to ensure we do not exceed shared memory limits
    while (2 * optimal_tile_width * optimal_tile_width * sizeof(float) > dev_prop.sharedMemPerBlock) {
        optimal_tile_width--;
    }

    std::cout << "==============================================================\n";
    std::cout << " DEVICE PROPERTIES & DYNAMIC CONFIGURATION\n";
    std::cout << "==============================================================\n";
    std::cout << " Device Name:              " << dev_prop.name << "\n";
    std::cout << " Total Global Memory:      " << (dev_prop.totalGlobalMem / (1024 * 1024)) << " MB\n";
    std::cout << " Max Threads per Block:    " << max_threads << "\n";
    std::cout << " Calculated Tile Width:    " << optimal_tile_width << "x" << optimal_tile_width << "\n";
    std::cout << "==============================================================\n\n";

    return 0;
}
