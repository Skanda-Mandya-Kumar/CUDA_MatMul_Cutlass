import csv,sys
rows={}
for r in csv.DictReader(sys.stdin):
    key=r['name'];rows.setdefault(key,[]).append(r)
for key,rs in rows.items():
    for r in sorted(rs,key=lambda r:float(r['ms'])):
        print(key,r['mode'],r['ms']+' ms',r['tflops']+' TFLOPS')
