// nvcc -O3 -std=c++17 GP_Matern_52.cu -arch=native -lcusolver -lcublas -o gp

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// beast helper

#define CK(x) do{ auto e=(x); if(e!=cudaSuccess){std::cerr<<"CUDA: "<<cudaGetErrorString(e)<<"\n"; std::exit(1);} }while(0)
#define SK(x) do{ if((x)!=CUSOLVER_STATUS_SUCCESS){std::cerr<<"cuSOLVER error\n"; std::exit(1);} }while(0)
#define BK(x) do{ if((x)!=CUBLAS_STATUS_SUCCESS){std::cerr<<"cuBLAS error\n"; std::exit(1);} }while(0)

#define SQRT_5 2.2360679774997896964

__global__ void matern52(const double* __restrict__ a, const double* __restrict__ b, double* __restrict__ K, int na, int nb, double l, double s) {
    // matern5/2
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= na || j >= nb) return;
    double r = fabs(a[i] - b[j]);
    double q = SQRT_5 * r / l;
    K[i + j*na] = s * (1.0 + q + q*q*(1.0/3.0)) * exp(-q);
}

__global__ void add_diag(double* M, int n, double v) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) M[i + i*n] += v;
}

__global__ void log_diag_sum(const double* M, double* out, int n) {
    // reduction
    __shared__ double s[256];
    int tid = threadIdx.x;
    double acc = 0;
    for (int i = tid; i < n; i += blockDim.x) acc += log(M[i + i*n]);
    s[tid] = acc;
    __syncthreads();
    for (int o = blockDim.x/2; o > 0; o >>= 1) {
        if (tid < o) s[tid] += s[tid + o];
        __syncthreads();
    }
    if (tid == 0) *out = s[0];
}

__global__ void pred_var(const double* Ks, const double* Z, double* v, int n, int m, double s) {
    // v[j] = max(s - \sum_i Ks[i,j] * Z[i,j], 0)
    int j = blockIdx.x*blockDim.x + threadIdx.x;
    if (j >= m) return;
    double acc = 0;
    for (int i = 0; i < n; ++i) acc += Ks[i + j*n] * Z[i + j*n];
    v[j] = fmax(s - acc, 0.0);
}

template<class F>
std::pair<std::array<double,3>, double>
nelder_mead(std::array<double,3> x0, F f, int max_it=200, double tol=1e-6) {
    using V = std::array<double,3>;
    auto add = [](V a, V b){ return V{a[0]+b[0], a[1]+b[1], a[2]+b[2]}; };
    auto sub = [](V a, V b){ return V{a[0]-b[0], a[1]-b[1], a[2]-b[2]}; };
    auto scl = [](V a, double t){ return V{a[0]*t, a[1]*t, a[2]*t}; };

    std::array<V,4> p; std::array<double,4> fv;
    p[0] = x0; fv[0] = f(p[0]);
    for (int i = 0; i < 3; ++i) { p[i+1] = x0; p[i+1][i] += 0.5; fv[i+1] = f(p[i+1]); }

    for (int it = 0; it < max_it; ++it) {
        std::array<int,4> ix{0,1,2,3};
        std::sort(ix.begin(), ix.end(), [&](int a, int b){return fv[a]<fv[b];});
        if (fv[ix[3]] - fv[ix[0]] < tol) break;

        V c  = scl(add(add(p[ix[0]], p[ix[1]]), p[ix[2]]), 1.0/3.0);
        V xr = sub(scl(c, 2.0), p[ix[3]]);
        double fr = f(xr);
        if (fr < fv[ix[0]]) {
            V xe = sub(scl(c, 3.0), scl(p[ix[3]], 2.0));
            double fe = f(xe);
            if (fe < fr) { p[ix[3]] = xe; fv[ix[3]] = fe; }
            else         { p[ix[3]] = xr; fv[ix[3]] = fr; }
        } else if (fr < fv[ix[2]]) {
            p[ix[3]] = xr; fv[ix[3]] = fr;
        } else {
            V xc = scl(add(c, p[ix[3]]), 0.5);
            double fc = f(xc);
            if (fc < fv[ix[3]]) { p[ix[3]] = xc; fv[ix[3]] = fc; }
            else {
                for (int k = 1; k < 4; ++k) {
                    p[ix[k]]  = scl(add(p[ix[0]], p[ix[k]]), 0.5);
                    fv[ix[k]] = f(p[ix[k]]);
                }
            }
        }
    }
    int bi = 0; for (int i = 1; i < 4; ++i) if (fv[i] < fv[bi]) bi = i;
    return {p[bi], fv[bi]};
}

class GP {
    cusolverDnHandle_t solver_;
    cublasHandle_t     blas_;

    int     n_ = 0;
    double  mean_y_, l_, s_, noise_;
    double *d_x_=0, *d_y_=0, *d_K_=0, *d_alpha_=0, *d_work_=0, *d_scratch_=0;
    int    *d_info_=0;
    int     lwork_ = 0;

public:
    GP()  { SK(cusolverDnCreate(&solver_)); BK(cublasCreate(&blas_)); }
    ~GP() { cudaFree(d_x_); cudaFree(d_y_); cudaFree(d_K_); cudaFree(d_alpha_);
            cudaFree(d_work_); cudaFree(d_info_); cudaFree(d_scratch_);
            cusolverDnDestroy(solver_); cublasDestroy(blas_); }

    double l() const { return l_; }
    double s() const { return s_; }

    double nll(double log_l, double log_s, double log_n) {
        double l = exp(log_l), s = exp(log_s), noise = exp(log_n);
        int n = n_;

        dim3 b(16,16), g((n+15)/16, (n+15)/16);
        matern52<<<g,b>>>(d_x_, d_x_, d_K_, n, n, l, s);
        add_diag<<<(n+255)/256, 256>>>(d_K_, n, noise);

        SK(cusolverDnDpotrf(solver_, CUBLAS_FILL_MODE_LOWER, n,
                            d_K_, n, d_work_, lwork_, d_info_));
        int info; CK(cudaMemcpy(&info, d_info_, sizeof(int), cudaMemcpyDeviceToHost));
        if (info != 0) return 1e10;

        CK(cudaMemcpy(d_alpha_, d_y_, n*sizeof(double), cudaMemcpyDeviceToDevice));
        SK(cusolverDnDpotrs(solver_, CUBLAS_FILL_MODE_LOWER, n, 1,
                            d_K_, n, d_alpha_, n, d_info_));

        double yda;
        BK(cublasDdot(blas_, n, d_y_, 1, d_alpha_, 1, &yda));

        log_diag_sum<<<1,256>>>(d_K_, d_scratch_, n);
        double logdet;
        CK(cudaMemcpy(&logdet, d_scratch_, sizeof(double), cudaMemcpyDeviceToHost));

        return 0.5 * yda + logdet;
    }

    void fit(const std::vector<double>& x, const std::vector<double>& y,
             int n_restarts = 10, unsigned seed = 0)
    {
        n_ = (int)x.size();
        mean_y_ = std::accumulate(y.begin(), y.end(), 0.0) / n_;
        std::vector<double> yc(n_);
        for (int i = 0; i < n_; ++i) yc[i] = y[i] - mean_y_;

        CK(cudaMalloc(&d_x_, n_*sizeof(double)));
        CK(cudaMalloc(&d_y_, n_*sizeof(double)));
        CK(cudaMalloc(&d_K_, n_*n_*sizeof(double)));
        CK(cudaMalloc(&d_alpha_, n_*sizeof(double)));
        CK(cudaMalloc(&d_info_, sizeof(int)));
        CK(cudaMalloc(&d_scratch_, sizeof(double)));
        CK(cudaMemcpy(d_x_, x.data(), n_*sizeof(double), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y_, yc.data(), n_*sizeof(double), cudaMemcpyHostToDevice));

        SK(cusolverDnDpotrf_bufferSize(solver_, CUBLAS_FILL_MODE_LOWER,
                                       n_, d_K_, n_, &lwork_));
        CK(cudaMalloc(&d_work_, lwork_*sizeof(double)));

        const double lo_l=std::log(1e-3), hi_l=std::log(10.0);
        const double lo_s=std::log(1e-3), hi_s=std::log(1e6);
        const double lo_n=std::log(1e-3), hi_n=std::log(1e6);
        auto clamp3 = [&](std::array<double,3> t){
            t[0] = std::min(std::max(t[0], lo_l), hi_l);
            t[1] = std::min(std::max(t[1], lo_s), hi_s);
            t[2] = std::min(std::max(t[2], lo_n), hi_n);
            return t;
        };
        auto fun = [&](std::array<double,3> t){
            t = clamp3(t);
            return nll(t[0], t[1], t[2]);
        };

        std::mt19937 rng(seed);
        auto unif = [&](double a, double b){
            return a + std::uniform_real_distribution<double>(0,1)(rng) * (b-a);
        };

        std::array<double,3> best_t{std::log(0.2), 0.0, 0.0};
        double best_f = 1e18;
        for (int r = 0; r < n_restarts; ++r) {
            std::array<double,3> x0 = (r == 0)
                ? std::array<double,3>{std::log(0.2), 0.0, 0.0}
                : std::array<double,3>{unif(lo_l,hi_l), unif(lo_s,hi_s), unif(lo_n,hi_n)};
            auto [t, f] = nelder_mead(x0, fun);
            if (f < best_f) { best_f = f; best_t = clamp3(t); }
        }

        l_ = exp(best_t[0]); s_ = exp(best_t[1]); noise_ = exp(best_t[2]);
        nll(best_t[0], best_t[1], best_t[2]);
    }

    std::pair<std::vector<double>, std::vector<double>>
    predict(const std::vector<double>& xn) {
        int m = (int)xn.size();
        double *d_xn,*d_Ks,*d_Z,*d_mu,*d_v;
        CK(cudaMalloc(&d_xn, m*sizeof(double)));
        CK(cudaMalloc(&d_Ks, n_*m*sizeof(double)));
        CK(cudaMalloc(&d_Z,  n_*m*sizeof(double)));
        CK(cudaMalloc(&d_mu, m*sizeof(double)));
        CK(cudaMalloc(&d_v,  m*sizeof(double)));
        CK(cudaMemcpy(d_xn, xn.data(), m*sizeof(double), cudaMemcpyHostToDevice));

        dim3 b(16,16), g((m+15)/16, (n_+15)/16);
        matern52<<<g,b>>>(d_x_, d_xn, d_Ks, n_, m, l_, s_);

        double one=1.0, zero=0.0;
        BK(cublasDgemv(blas_, CUBLAS_OP_T, n_, m,
                       &one, d_Ks, n_, d_alpha_, 1, &zero, d_mu, 1));

        CK(cudaMemcpy(d_Z, d_Ks, n_*m*sizeof(double), cudaMemcpyDeviceToDevice));
        SK(cusolverDnDpotrs(solver_, CUBLAS_FILL_MODE_LOWER, n_, m,
                            d_K_, n_, d_Z, n_, d_info_));

        pred_var<<<(m+255)/256, 256>>>(d_Ks, d_Z, d_v, n_, m, s_);

        std::vector<double> mu(m), v(m);
        CK(cudaMemcpy(mu.data(), d_mu, m*sizeof(double), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data(),  d_v,  m*sizeof(double), cudaMemcpyDeviceToHost));
        for (auto& u : mu) u += mean_y_;
        std::vector<double> sd(m);
        for (int i = 0; i < m; ++i) sd[i] = std::sqrt(v[i]);

        cudaFree(d_xn); cudaFree(d_Ks); cudaFree(d_Z); cudaFree(d_mu); cudaFree(d_v);
        return {mu, sd};
    }
};

static void read_csv(const std::string& path,
                     std::vector<double>& x, std::vector<double>& y) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream ss(line);
        double a, b;
        if (ss >> a >> b) { x.push_back(a); y.push_back(b); }
    }
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: gp train.csv test.csv\n"; return 1; }

    std::vector<double> xt, yt, xe, ye;
    read_csv(argv[1], xt, yt);
    read_csv(argv[2], xe, ye);

    double lo = *std::min_element(xt.begin(), xt.end());
    double hi = *std::max_element(xt.begin(), xt.end());
    auto scale = [&](std::vector<double>& v){
        for (auto& x : v) x = 2.0 * (x - lo) / (hi - lo) - 1.0;
    };
    scale(xt); scale(xe);

    GP gp;
    gp.fit(xt, yt, 10, 0);
    auto [mu, sd] = gp.predict(xe);

    double mse = 0;
    for (size_t i = 0; i < ye.size(); ++i) mse += (ye[i]-mu[i]) * (ye[i]-mu[i]);
    mse /= ye.size();

    std::cout << "length_scale=" << gp.l() << "  signal_var=" << gp.s() << "\n";
    std::cout << "RMSE=" << std::sqrt(mse) << "\n";
}

