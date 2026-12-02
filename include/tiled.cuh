#pragma once
#include "check.cuh"
template<int T> __global__ void tiled_kernel(const float*a,const float*b,float*c,int m,int n,int k){
 __shared__ float as[T][T],bs[T][T];
 int x=threadIdx.x,y=threadIdx.y,i=blockIdx.y*T+y,j=blockIdx.x*T+x;float s=0;
 for(int q=0;q<k;q+=T){
 as[y][x]=(i<m&&q+x<k)?a[size_t(i)*k+q+x]:0;
 bs[y][x]=(q+y<k&&j<n)?b[size_t(q+y)*n+j]:0;
 __syncthreads();
 #pragma unroll
 for(int t=0;t<T;t++)s=fmaf(as[y][t],bs[t][x],s);
 __syncthreads();
 }
 if(i<m&&j<n)c[size_t(i)*n+j]=s;
}
template<int T> void tiled(const float*a,const float*b,float*c,int m,int n,int k){tiled_kernel<T><<<dim3((n+T-1)/T,(m+T-1)/T),dim3(T,T)>>>(a,b,c,m,n,k);check(cudaGetLastError());}
