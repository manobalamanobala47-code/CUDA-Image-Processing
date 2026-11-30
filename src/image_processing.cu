
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

using namespace std;
using namespace chrono;

#define WIDTH 32
#define HEIGHT 32
#define NUM_IMAGES 1000

// CPU grayscale
void cpuGrayscale(
    const unsigned char* input,
    unsigned char* output,
    int pixels
) {
    for (int i = 0; i < pixels; i++) {
        int r = input[i * 3];
        int g = input[i * 3 + 1];
        int b = input[i * 3 + 2];

        output[i] = (299*r + 587*g + 114*b + 500) / 1000;
    }
}

// GPU CUDA kernel
__global__ void grayscaleKernel(
    const unsigned char* input,
    unsigned char* output,
    int pixels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < pixels) {
        int r = input[idx * 3];
        int g = input[idx * 3 + 1];
        int b = input[idx * 3 + 2];

        output[idx] = (299*r + 587*g + 114*b + 500) / 1000;
    }
}

int main() {

    int pixels = NUM_IMAGES * WIDTH * HEIGHT;
    int rgbBytes = pixels * 3;

    vector<unsigned char> input(rgbBytes);
    vector<unsigned char> cpuOutput(pixels);
    vector<unsigned char> gpuOutput(pixels);

    ifstream file("input_rgb.bin", ios::binary);

    if (!file) {
        cout << "Input file not found!" << endl;
        return 1;
    }

    file.read((char*)input.data(), rgbBytes);
    file.close();

    cout << "CUDA Batch Image Processing" << endl;
    cout << "Images: " << NUM_IMAGES << endl;
    cout << "Image size: 32 x 32" << endl;

    // CPU execution
    auto cpuStart = high_resolution_clock::now();

    cpuGrayscale(input.data(), cpuOutput.data(), pixels);

    auto cpuEnd = high_resolution_clock::now();

    double cpuTime = duration<double, milli>(
        cpuEnd - cpuStart
    ).count();

    // GPU memory allocation
    unsigned char *d_input, *d_output;

    cudaMalloc(&d_input, rgbBytes);
    cudaMalloc(&d_output, pixels);

    auto gpuStart = high_resolution_clock::now();

    cudaMemcpy(d_input, input.data(), rgbBytes,
               cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (pixels + threads - 1) / threads;

    // Launch CUDA kernel
    grayscaleKernel<<<blocks, threads>>>(
        d_input, d_output, pixels
    );

    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess) {
        cout << cudaGetErrorString(error) << endl;
        return 1;
    }

    cudaDeviceSynchronize();

    cudaMemcpy(gpuOutput.data(), d_output, pixels,
               cudaMemcpyDeviceToHost);

    auto gpuEnd = high_resolution_clock::now();

    double gpuTime = duration<double, milli>(
        gpuEnd - gpuStart
    ).count();

    // Save outputs
    ofstream cpuFile("cpu_grayscale.bin", ios::binary);
    cpuFile.write((char*)cpuOutput.data(), pixels);
    cpuFile.close();

    ofstream gpuFile("gpu_grayscale.bin", ios::binary);
    gpuFile.write((char*)gpuOutput.data(), pixels);
    gpuFile.close();

    // Compare results
    int errors = 0;

    for (int i = 0; i < pixels; i++) {
        if (cpuOutput[i] != gpuOutput[i])
            errors++;
    }

    cout << "\n----- RESULTS -----" << endl;
    cout << "CPU Time: " << cpuTime << " ms" << endl;
    cout << "GPU Time (including transfers): "
         << gpuTime << " ms" << endl;

    cout << "Total pixels processed: " << pixels << endl;
    cout << "CUDA blocks: " << blocks << endl;
    cout << "Threads per block: " << threads << endl;
    cout << "Mismatched pixels: " << errors << endl;

    if (errors == 0)
        cout << "CPU and GPU outputs match!" << endl;

    cout << "GPU processing completed!" << endl;

    cudaFree(d_input);
    cudaFree(d_output);

    return errors == 0 ? 0 : 1;
}
