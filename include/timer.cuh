#pragma once
#include "check.cuh"
template<class F> float time_ms(F f,int reps){
 for(int i=0;i<3;i++)f();check(cudaDeviceSynchronize());
 cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
 check(cudaEventRecord(a));for(int i=0;i<reps;i++)f();check(cudaEventRecord(b));check(cudaEventSynchronize(b));
 float ms;check(cudaEventElapsedTime(&ms,a,b));cudaEventDestroy(a);cudaEventDestroy(b);return ms/reps;
}
