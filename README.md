
# CUDA-Based Batch Image Processing

## Project Description
This project performs batch image processing using CUDA C++.
It converts 1000 RGB images from the CIFAR-10 dataset
into grayscale images using GPU parallel processing.

## Dataset
- Dataset: CIFAR-10
- Images processed: 1000
- Image dimensions: 32 x 32
- Format: RGB

## Technologies
- C++
- CUDA 13.0
- NVIDIA Tesla T4
- Python
- Google Colab

## Processing
1. Load RGB image data.
2. Perform grayscale conversion using CPU.
3. Perform grayscale conversion using a CUDA GPU kernel.
4. Compare CPU and GPU execution times.
5. Verify output correctness.

## Performance Results
- CPU Time: 2.50591 ms
- GPU Time: 1.30206 ms
- GPU Speedup: 1.93x
- Mismatched Pixels: 0

## Compilation
nvcc -O2 src/image_processing.cu -o image_processing

## Execution
./image_processing

The input_rgb.bin file must be in the working directory.

## Result
CPU and GPU outputs match successfully.
1000 images processed using NVIDIA Tesla T4.
