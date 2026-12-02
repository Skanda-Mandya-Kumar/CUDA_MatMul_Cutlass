#pragma once
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
inline double verify(const std::vector<float>& a,const std::vector<float>& b){
 if(a.size()!=b.size())throw std::runtime_error("size mismatch");double worst=0;
 for(size_t i=0;i<a.size();i++){double e=std::abs(double(a[i])-b[i]);if(!std::isfinite(e)||e>0.02+0.002*std::abs(b[i]))throw std::runtime_error("numerical mismatch");worst=std::max(worst,e);}
 return worst;
}
