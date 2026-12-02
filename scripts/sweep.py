import argparse,csv,subprocess,sys
p=argparse.ArgumentParser();p.add_argument('shapes');p.add_argument('--exe',default='./build/gemm');p.add_argument('--modes',default='tensor64,tensor128');p.add_argument('--reps',type=int,default=10);a=p.parse_args()
print('name,mode,m,n,k,ms,tflops,max_sample_error,ideal_flops_per_byte')
with open(a.shapes) as f:
    for r in csv.DictReader(f):
        for mode in a.modes.split(','):
            q=subprocess.run([a.exe,mode,r['m'],r['n'],r['k'],str(a.reps)],capture_output=True,text=True)
            if q.returncode: print(r['name'],mode,q.stderr.strip(),file=sys.stderr);continue
            print(r['name']+','+q.stdout.strip(),flush=True)
