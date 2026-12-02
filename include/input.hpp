#pragma once
#include <random>
#include <vector>
inline std::vector<float> inputs(size_t n,unsigned seed){std::mt19937 g(seed);std::uniform_real_distribution<float>d(-0.5f,0.5f);std::vector<float> v(n);for(auto& x:v)x=d(g);return v;}
