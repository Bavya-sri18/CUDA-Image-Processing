#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>

using namespace std;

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
        cerr << "Input file missing" << endl;
        return 1;
    }

    file.read((char*)input.data(), input.size());
    if (!file)
    {
        cerr << "Input read failed" << endl;
        return 1;
    }

    auto start = chrono::high_resolution_clock::now();

    for (int i = 0; i < pixels; i++)
    {
        float r = input[i * 3];
        float g = input[i * 3 + 1];
        float b = input[i * 3 + 2];

        output[i] = (unsigned char)(
            0.299f * r + 0.587f * g + 0.114f * b
        );
    }

    auto end = chrono::high_resolution_clock::now();

    double cpuTime =
        chrono::duration<double, milli>(end - start).count();

    ofstream out("cpu_output.raw", ios::binary);
    out.write((char*)output.data(), output.size());
    out.close();

    cout << "CPU grayscale completed." << endl;
    cout << "CPU processing time: " << cpuTime << " ms" << endl;

    return 0;
}
