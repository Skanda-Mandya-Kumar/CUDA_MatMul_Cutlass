def systolic(a,b):
    m,k,n=len(a),len(b),len(b[0])
    assert all(len(r)==k for r in a) and all(len(r)==n for r in b)
    c=[[0]*n for _ in range(m)]
    east=[[0]*n for _ in range(m)]; south=[[0]*n for _ in range(m)]
    for t in range(m+n+k-2):
        ne=[[0]*n for _ in range(m)]; ns=[[0]*n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                x=east[i][j-1] if j else (a[i][t-i] if 0<=t-i<k else 0)
                y=south[i-1][j] if i else (b[t-j][j] if 0<=t-j<k else 0)
                c[i][j]+=x*y;ne[i][j]=x;ns[i][j]=y
        east,south=ne,ns
    return c
if __name__=='__main__': print(systolic([[1,2],[3,4]],[[5,6],[7,8]]))
