#include <cuda_runtime.h>
#include <iostream>
int main(){cudaDeviceProp p{};if(cudaGetDeviceProperties(&p,0)!=cudaSuccess)return 1;std::cout<<p.name<<" SMs="<<p.multiProcessorCount<<" warp="<<p.warpSize<<" maxThreadsPerSM="<<p.maxThreadsPerMultiProcessor<<" sharedPerSM="<<p.sharedMemPerMultiprocessor<<" registersPerSM="<<p.regsPerMultiprocessor<<"\n";}
