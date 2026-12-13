#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

using namespace std;

#define CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << cudaGetErrorString(err) << endl; \
        return 1; \
    } \
} while(0)

__global__ void grayscaleGPU(
    const unsigned char* input,
    unsigned char* output,
    int totalPixels)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < totalPixels)
    {
        float r = input[i * 3];
        float g = input[i * 3 + 1];
        float b = input[i * 3 + 2];

        output[i] = (unsigned char)(
            0.299f * r + 0.587f * g + 0.114f * b
        );
    }
}

int main()
{
    const int width = 512;
    const int height = 512;
    const int pixels = width * height;

    vector<unsigned char> input(pixels * 3);
    vector<unsigned char> output(pixels);

    ifstream file("input_rgb.raw", ios::binary);
    if (!file)
    {
        cerr << "Cannot open input_rgb.raw" << endl;
        return 1;
    }

    file.read((char*)input.data(), input.size());
    if (!file)
    {
        cerr << "Failed to read input image" << endl;
        return 1;
    }
    file.close();

    unsigned char *d_input, *d_output;

    CHECK(cudaMalloc(&d_input, input.size()));
    CHECK(cudaMalloc(&d_output, output.size()));

    auto totalStart = chrono::high_resolution_clock::now();

    CHECK(cudaMemcpy(d_input, input.data(), input.size(),
                    cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (pixels + threads - 1) / threads;

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaEventRecord(start));

    grayscaleGPU<<<blocks, threads>>>(d_input, d_output, pixels);

    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float kernelTime = 0;
    CHECK(cudaEventElapsedTime(&kernelTime, start, stop));

    CHECK(cudaMemcpy(output.data(), d_output, output.size(),
                    cudaMemcpyDeviceToHost));

    auto totalEnd = chrono::high_resolution_clock::now();

    double totalTime =
        chrono::duration<double, milli>(totalEnd - totalStart).count();

    ofstream out("gpu_output.raw", ios::binary);
    out.write((char*)output.data(), output.size());
    out.close();

    cout << "GPU image processing completed." << endl;
    cout << "Image: " << width << " x " << height << endl;
    cout << "GPU kernel time: " << kernelTime << " ms" << endl;
    cout << "GPU total processing time: " << totalTime << " ms" << endl;
    cout << "Output saved to gpu_output.raw" << endl;

    cudaFree(d_input);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}
