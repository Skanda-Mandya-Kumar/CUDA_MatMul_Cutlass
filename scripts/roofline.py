import argparse
p=argparse.ArgumentParser()
for x in ['m','n','k']:p.add_argument(x,type=int)
p.add_argument('--bytes',type=int,default=2);p.add_argument('--bandwidth-gbs',type=float,required=True);p.add_argument('--peak-tflops',type=float,required=True)
a=p.parse_args();i=2*a.m*a.n*a.k/(a.bytes*(a.m*a.k+a.k*a.n)+4*a.m*a.n)
print('ideal FLOP/byte',i,'upper bound TFLOPS',min(a.peak_tflops,i*a.bandwidth_gbs/1000))
