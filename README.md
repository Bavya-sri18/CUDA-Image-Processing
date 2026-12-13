# GPU-Accelerated Image Processing Using CUDA

## Project Overview
This project demonstrates grayscale image conversion using CPU and NVIDIA CUDA GPU processing. It compares execution time and validates the output produced by both implementations.

## Objectives
- Implement grayscale conversion using CPU.
- Implement parallel grayscale conversion using CUDA.
- Compare CPU and GPU execution times.
- Validate output accuracy.
- Visualize performance comparison.

## Technologies Used
- C++
- NVIDIA CUDA
- Google Colab
- Python
- NumPy
- Matplotlib

## Algorithm
The RGB image is converted into grayscale using:

Gray = 0.299R + 0.587G + 0.114B

The CPU processes pixels sequentially, while the CUDA GPU kernel processes multiple pixels in parallel.

## Performance Analysis
CPU processing time, GPU kernel time, and GPU total processing time are measured and compared using a bar chart.

## Validation
CPU and GPU grayscale outputs are compared pixel by pixel to verify correctness.

## Files
- gpu_gray.cu: CUDA implementation
- cpu_gray_real.cpp: CPU implementation
- input_rgb.raw: Input RGB image data
- cpu_output.raw: CPU grayscale output
- gpu_output.raw: GPU grayscale output
- gpu_grayscale.png: Generated grayscale image
- performance_comparison.png: CPU-GPU performance chart

## How to Run

Compile CPU:
g++ -O2 cpu_gray_real.cpp -o cpu_gray_real

Run CPU:
./cpu_gray_real

Compile CUDA:
nvcc gpu_gray.cu -o gpu_gray

Run CUDA:
./gpu_gray

## Conclusion
This project demonstrates parallel image processing using CUDA and compares GPU kernel performance with CPU processing. It also verifies output correctness through pixel-wise comparison.
