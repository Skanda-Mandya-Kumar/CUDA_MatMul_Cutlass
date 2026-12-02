#pragma once
#include "check.cuh"
__global__ void naive_kernel(const float* a,const float* b,float* c,int m,int n,int k){
 int j=blockIdx.x*blockDim.x+threadIdx.x,i=blockIdx.y*blockDim.y+threadIdx.y;
 if(i<m&&j<n){float s=0;for(int q=0;q<k;q++)s=fmaf(a[size_t(i)*k+q],b[size_t(q)*n+j],s);c[size_t(i)*n+j]=s;}
}
inline void naive(const float*a,const float*b,float*c,int m,int n,int k){naive_kernel<<<dim3((n+15)/16,(m+15)/16),dim3(16,16)>>>(a,b,c,m,n,k);check(cudaGetLastError());}
