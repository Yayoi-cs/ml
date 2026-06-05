// nvcc -std=c++17 -arch=native lsm.cu -o lsm

#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <filesystem>
#include <cmath>

#include "tsunekernel.hpp"

using std::vector;
using std::string;
namespace fs = std::filesystem;

void parse_csv(string& path, vector<double> &x, vector<double> &y) {
    if (!fs::exists(path)) { std::cerr << "[fuck] what's that bro 😂: " << path << "\n"; exit(1); }
    std::ifstream f(path);
    string line;
    while(std::getline(f, line)) {
        std::istringstream ss(line);
        double t_a, t_b;
        if (ss >> t_a >> t_b) {
            x.push_back(t_a);
            y.push_back(t_b);
        }
    }
}

__global__ void scale_kernel(double *x, int n, double x_min, double x_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double range = x_max - x_min;
        if (range > 0.0) { x[i] = -1.0 + 2.0 * (x[i] - x_min) / range; }
    }
}

__global__ void build_normal_equations(const double *x, const double *y, double *A, double *B, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < n) {
        for (int r = 0; r < m; ++r) {
            double b_val = y[i] * pow(x[i], r);
            atomicAdd(&B[r], b_val);
            for (int c = 0; c < m; ++c) {
                double a_val = pow(x[i], r + c);
                atomicAdd(&A[r * m + c], a_val);
            }
        }
    }
}

__global__ void predict_kernel(const double *x, double *y, const double *w, int n, int m) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double xi = x[i];
        double yi = 0.0;
        double xi_p = 1.0;
        rep(j,m) {
            yi += w[j] * xi_p;
            xi_p *= xi;
        }
        y[i] = yi;
    }
}

int main(int argc, char **argv) {
    if (argc != 3) { std::cerr << "[fuck] usage ./lsm train.csv degree\n"; exit(1); }

    string train_path = argv[1];
    vector<double> x, y;
    parse_csv(train_path, x, y);

    double lo = *std::min_element(x.begin(), x.end());
    double hi = *std::max_element(x.begin(), x.end());
    int N = x.size();
    int degree = std::stoi(argv[2]);
    int M = degree + 1;

    if (N <= degree) { std::cerr << "Oh shit! too high degree\n"; exit(1); }

    double *gpu_x, *gpu_y, *gpu_A, *gpu_B, *gpu_w;
    cudaMalloc(&gpu_x, N * sizeof(double));
    cudaMalloc(&gpu_y, N * sizeof(double));
    cudaMalloc(&gpu_A, M * M * sizeof(double));
    cudaMalloc(&gpu_B, M * sizeof(double));
    cudaMalloc(&gpu_w, M * sizeof(double));

    cudaMemcpy(gpu_x, x.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_y, y.data(), N * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(gpu_A, 0, M * M * sizeof(double));
    cudaMemset(gpu_B, 0, M * sizeof(double));

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    scale_kernel<<<blocksPerGrid, threadsPerBlock>>>(gpu_x, N, lo, hi);
    cudaDeviceSynchronize();

    build_normal_equations<<<blocksPerGrid, threadsPerBlock>>>(gpu_x, gpu_y, gpu_A, gpu_B, N, M);
    cudaDeviceSynchronize();

    solve_gaussian<<<1, 1>>>(gpu_A, gpu_B, gpu_w, M);
    cudaDeviceSynchronize();

    vector<double> weights(M);
    cudaMemcpy(weights.data(), gpu_w, M * sizeof(double), cudaMemcpyDeviceToHost);

    rep(i,M) { std::cout << "w[" << i << "] = " << weights[i] << "\n"; }

    double xt[] = {1.0 ,13.0 ,20.0 ,21.0 ,24.0 ,25.0 ,29.0 ,32.0 ,37.0 ,39.0 ,40.0 ,41.0 ,43.0 ,46.0 ,68.0 ,70.0 ,73.0 ,76.0 ,78.0 ,79.0 ,80.0 ,82.0 ,85.0 ,87.0 ,91.0 ,96.0 ,102.0 ,104.0 ,107.0 ,109.0 ,112.0 ,115.0 ,116.0 ,117.0 ,118.0 ,124.0 ,127.0 ,131.0 ,134.0 ,136.0 ,138.0 ,139.0 ,147.0 ,151.0 ,155.0 ,158.0 ,159.0 ,163.0 ,171.0 ,175.0 ,182.0 ,185.0 ,189.0 ,192.0 ,193.0 ,194.0 ,195.0 ,199.0 ,200.0 ,202.0 ,208.0 ,209.0 ,211.0 ,217.0 ,218.0 ,223.0 ,225.0 ,227.0 ,228.0 ,229.0 ,232.0 ,239.0 ,241.0 ,244.0 ,249.0 ,251.0 ,253.0 ,255.0 ,260.0 ,261.0 ,262.0 ,264.0 ,274.0 ,279.0 ,280.0 ,281.0 ,285.0 ,287.0 ,289.0 ,291.0 ,298.0 ,300.0 ,301.0 ,310.0 ,311.0 ,316.0 ,319.0 ,331.0 ,334.0 ,337.0 ,338.0 ,340.0 ,341.0 ,342.0 ,343.0 ,346.0 ,348.0 ,350.0 ,351.0 ,356.0 ,358.0 ,359.0 ,362.0 ,364.0 ,366.0 ,373.0 ,376.0 ,382.0 ,386.0 ,391.0 ,395.0 ,397.0 ,400.0 ,401.0 ,403.0 ,405.0 ,412.0 ,414.0 ,416.0 ,418.0 ,427.0 ,429.0 ,434.0 ,436.0 ,438.0 ,444.0 ,445.0 ,446.0 ,447.0 ,452.0 ,453.0 ,454.0 ,455.0 ,456.0 ,461.0 ,464.0 ,466.0 ,470.0 ,474.0 ,476.0 ,477.0 ,481.0 ,491.0 ,495.0 ,496.0 ,497.0 ,498.0 ,506.0 ,508.0 ,519.0 ,520.0 ,522.0 ,523.0 ,530.0 ,532.0 ,533.0 ,534.0 ,541.0 ,546.0 ,548.0 ,552.0 ,558.0 ,562.0 ,567.0 ,571.0 ,572.0 ,580.0 ,582.0 ,584.0 ,586.0 ,589.0 ,591.0 ,592.0 ,601.0 ,605.0 ,606.0 ,609.0 ,611.0 ,612.0 ,615.0 ,621.0 ,624.0 ,627.0 ,631.0 ,632.0 ,634.0 ,636.0 ,641.0 ,652.0 ,654.0 ,658.0 ,661.0 ,665.0 ,666.0 ,668.0 ,670.0 ,673.0 ,674.0 ,675.0 ,678.0 ,679.0 ,680.0 ,682.0 ,683.0 ,685.0 ,686.0 ,691.0 ,692.0 ,697.0 ,706.0 ,714.0 ,716.0 ,721.0 ,723.0 ,726.0 ,729.0 ,732.0 ,734.0 };
    int N_test = sizeof(xt) / sizeof(xt[0]);

    double *gpu_xt, *gpu_yt;
    cudaMalloc(&gpu_xt, N_test * sizeof(double));
    cudaMalloc(&gpu_yt, N_test * sizeof(double));
    cudaMemcpy(gpu_xt, xt, N_test * sizeof(double), cudaMemcpyHostToDevice);

    int testBlocks = (N_test + threadsPerBlock - 1) / threadsPerBlock;
    
    scale_kernel<<<testBlocks, threadsPerBlock>>>(gpu_xt, N_test, lo, hi);
    cudaDeviceSynchronize();

    predict_kernel<<<testBlocks, threadsPerBlock>>>(gpu_xt, gpu_yt, gpu_w, N_test, M);
    cudaDeviceSynchronize();

    vector<double> yt(N_test);
    cudaMemcpy(yt.data(), gpu_yt, N_test * sizeof(double), cudaMemcpyDeviceToHost);

    rep(i, sizeof(xt)/sizeof(double)) { std::cout << xt[i] << "," << yt[i] << "\n"; }
    cudaFree(gpu_x); cudaFree(gpu_y); 
    cudaFree(gpu_A); cudaFree(gpu_B); cudaFree(gpu_w);

    return 0;
}

