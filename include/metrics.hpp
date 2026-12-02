#pragma once
inline double tflops(int m,int n,int k,double ms){return 2.0*m*n*k/(ms*1e9);}
inline double intensity(int m,int n,int k,int input_bytes){return 2.0*m*n*k/(input_bytes*(double(m)*k+double(k)*n)+4.0*m*n);}
