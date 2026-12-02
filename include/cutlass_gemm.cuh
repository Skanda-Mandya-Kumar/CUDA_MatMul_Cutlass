#pragma once
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/half.h>
#include <stdexcept>
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using Simt=cutlass::gemm::device::Gemm<float,Row,float,Row,float,Row>;
template<int M,int N,int K,int WM,int WN> using Tensor=cutlass::gemm::device::Gemm<
 cutlass::half_t,Row,cutlass::half_t,Col,float,Row,float,
 cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
 cutlass::gemm::GemmShape<M,N,K>,cutlass::gemm::GemmShape<WM,WN,K>,
 cutlass::gemm::GemmShape<16,8,16>,
 cutlass::epilogue::thread::LinearCombination<float,4,float,float>,
 cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3>;
using TensorSmall=Tensor<64,64,32,32,32>;
using TensorLarge=Tensor<128,128,32,64,64>;
template<class G,class A,class B> void cutlass_run(const A*a,const B*b,float*c,int m,int n,int k,int ldb){
 G op;typename G::Arguments args({m,n,k},{a,k},{b,ldb},{c,n},{c,n},{1.0f,0.0f});
 if(op.can_implement(args)!=cutlass::Status::kSuccess)throw std::runtime_error("unsupported CUTLASS shape/alignment");
 if(G::get_workspace_size(args)!=0)throw std::runtime_error("unexpected workspace");
 if(op(args)!=cutlass::Status::kSuccess)throw std::runtime_error("CUTLASS launch failed");
}
