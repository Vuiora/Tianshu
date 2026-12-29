"""Supplementary sensitivity to path discretisation; no node labels or thresholds retuned."""
from geometry import *
def main():
    results=[]
    for name,im,h in source():
        D=clearance(im)
        refs,_,_,cc=space(D)
        entry=cc[0][0]
        for stride in (16,8,4,2,1):
            dense=(D>=9).astype(np.uint8)
            # Shrink axial segments whose interiors pass too near occupancy.
            if stride==1:
                _,lab=cv2.connectedComponents(dense,connectivity=4)
                ids=[int(lab[y,x]) for y,x in refs]
            else:
                # Use a subdivided graph; odd-odd lattice positions do not connect.
                orig=8%stride
                g=dense[orig::stride,orig::stride]
                n,m=g.shape
                aux=np.zeros((2*n-1,2*m-1),dtype=np.uint8)
                aux[::2,::2]=g
                for i in range(stride+1):
                    subx=dense[orig::stride,orig+i:orig+i+(m-1)*stride:stride]
                    suby=dense[orig+i:orig+i+(n-1)*stride:stride,orig::stride]
                    if not i:
                        aux[::2,1::2]=subx
                        aux[1::2,::2]=suby
                    else:
                        aux[::2,1::2]&=subx
                        aux[1::2,::2]&=suby
                _,lab=cv2.connectedComponents(aux,connectivity=4)
                ids=[int(lab[2*((y-orig)//stride),2*((x-orig)//stride)]) for y,x in refs]
            from collections import Counter
            by=sorted(Counter(ids).values(),reverse=True)
            assert 0 not in ids
            if stride==16:assert by==list(map(len,cc))
            cum=np.cumsum(by)
            results.append(dict(layout=name,step_px=stride,entry_id=entry,targets=len(refs),from_entry=ids.count(ids[entry]),
                                best_one=by[0],best_three=sum(by[:3]),entry_share=ids.count(ids[entry])/len(refs),
                                best3_share=sum(by[:3])/len(refs),ideal_entries95=int(np.argmax(100*cum>=95*len(refs)))+1))
        assert np.all(np.diff([r['from_entry'] for r in results[-5:]])>=0)
    write_csv('refine.csv',results)
    for step in (16,8,4,2,1):
        R=[r for r in results if r['step_px']==step]
        print(step,[(k, round(float(np.median([r[k] for r in R])),5),sum(r[k]>=.95 for r in R)) for k in ('entry_share','best3_share')], 'sum',sum(r['from_entry'] for r in R),sum(r['best_three'] for r in R),'median entries95',np.median([r['ideal_entries95'] for r in R]))
if __name__=='__main__':main()
