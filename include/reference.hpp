#pragma once
#include <vector>
template<class A,class B> std::vector<float> reference(const A* a,const B* b,int m,int n,int k){
 std::vector<float> c(size_t(m)*n);
 for(int i=0;i<m;i++)for(int j=0;j<n;j++){double s=0;for(int q=0;q<k;q++)s+=double(float(a[size_t(i)*k+q]))*float(b[size_t(q)*n+j]);c[size_t(i)*n+j]=float(s);}
 return c;
}
