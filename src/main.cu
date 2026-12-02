#include "buffer.cuh"
#include "reference.hpp"
#include "naive.cuh"
#include "tiled.cuh"
#include "cutlass_gemm.cuh"
#include "timer.cuh"
#include "verify.hpp"
#include "input.hpp"
#include "metrics.hpp"
#include <iostream>
#include <string>
int main(int argc,char**argv){try{
 if(argc!=6)throw std::runtime_error("usage: gemm naive|tile8|tile16|tile32|simt|tensor64|tensor128 M N K reps");
 std::string mode=argv[1];int m=std::stoi(argv[2]),n=std::stoi(argv[3]),k=std::stoi(argv[4]),reps=std::stoi(argv[5]);
 if(m<=0||n<=0||k<=0||reps<=0)throw std::runtime_error("positive dimensions required");
 bool tensor=mode=="tensor64"||mode=="tensor128";
 auto a=inputs(size_t(m)*k,42),b=inputs(size_t(k)*n,43);std::vector<float> c(size_t(m)*n);
 Buffer<float> dc(c.size());check(cudaMemset(dc.p,0,c.size()*sizeof(float)));float ms;std::vector<float> ref;
 if(tensor){
 std::vector<cutlass::half_t> ah(a.size()),bh(b.size());
 for(size_t i=0;i<a.size();i++){ah[i]=cutlass::half_t(a[i]);a[i]=float(ah[i]);}
 for(int q=0;q<k;q++)for(int j=0;j<n;j++){auto x=cutlass::half_t(b[size_t(q)*n+j]);bh[size_t(j)*k+q]=x;b[size_t(q)*n+j]=float(x);}
 Buffer<cutlass::half_t> da(ah.size()),db(bh.size());
 check(cudaMemcpy(da.p,ah.data(),ah.size()*sizeof(ah[0]),cudaMemcpyHostToDevice));check(cudaMemcpy(db.p,bh.data(),bh.size()*sizeof(bh[0]),cudaMemcpyHostToDevice));
 ms=time_ms([&]{if(mode=="tensor64")cutlass_run<TensorSmall>(da.p,db.p,dc.p,m,n,k,k);else cutlass_run<TensorLarge>(da.p,db.p,dc.p,m,n,k,k);},reps);
 }else{
 Buffer<float> da(a.size()),db(b.size());check(cudaMemcpy(da.p,a.data(),a.size()*4,cudaMemcpyHostToDevice));check(cudaMemcpy(db.p,b.data(),b.size()*4,cudaMemcpyHostToDevice));
 ms=time_ms([&]{if(mode=="naive")naive(da.p,db.p,dc.p,m,n,k);else if(mode=="tile8")tiled<8>(da.p,db.p,dc.p,m,n,k);else if(mode=="tile16")tiled<16>(da.p,db.p,dc.p,m,n,k);else if(mode=="tile32")tiled<32>(da.p,db.p,dc.p,m,n,k);else if(mode=="simt")cutlass_run<Simt>(da.p,db.p,dc.p,m,n,k,n);else throw std::runtime_error("unknown mode");},reps);
 }
 check(cudaMemcpy(c.data(),dc.p,c.size()*4,cudaMemcpyDeviceToHost));
 // Check a deterministic subset of output entries for large workloads.
 double err=0;size_t stride=std::max<size_t>(1,c.size()/256);
 for(size_t idx=0;idx<c.size();idx+=stride){int i=idx/n,j=idx%n;double s=0;for(int q=0;q<k;q++)s+=double(a[size_t(i)*k+q])*b[size_t(q)*n+j];double e=std::abs(c[idx]-s);if(!std::isfinite(e)||e>0.02+0.002*std::abs(s))throw std::runtime_error("verification failed");err=std::max(err,e);}
 std::cout<<mode<<","<<m<<","<<n<<","<<k<<","<<ms<<","<<tflops(m,n,k,ms)<<","<<err<<","<<intensity(m,n,k,tensor?2:4)<<"\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
