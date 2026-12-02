#pragma once
#include "check.cuh"
template<class T> struct Buffer{
 T* p=nullptr; explicit Buffer(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
 ~Buffer(){cudaFree(p);} Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
};
