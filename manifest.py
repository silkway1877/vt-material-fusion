from pathlib import Path
import csv,re,zipfile
def pairs(names):
    pools=[{},{}]
    for name in names:
        for i,folder in enumerate(['/ImageScans/Flash/','/FricScans/FSR2/']):
            if folder not in name or name.endswith('/'): continue
            split,file=name.split(folder)[1].split('/')
            m=re.fullmatch(r'(?:Flash_)?(.+?)_(?:Image_\d+|FrictionFSR2_Movement)_(train|test)(\d+)\.(?:jpg|txt)',file,re.I)
            if not m: raise ValueError(file)
            material,part,num=m.groups()
            assert split.lower().startswith(part)
            key=split,material,int(num) if i else int(re.search(r"_Image_(\d+)",file,re.I)[1])
            assert key not in pools[i]
            pools[i][key]=name
    a,b=pools
    print(len(a),len(b),len(a.keys()&b.keys()),list(a.keys()^b.keys())[:3])
    assert a.keys()==b.keys() and len(a)==2160
    assert all(len({k[1] for k in a if k[0]==s})==108 for s in ['Training','Testing'])
    return [(*k,a[k],b[k]) for k in sorted(a)]
if __name__=='__main__':
    names=Path('files.txt').read_text().splitlines() if not Path('LMT.zip').exists() or Path('LMT.zip').stat().st_size<3345334381 else zipfile.ZipFile('LMT.zip').namelist()
    with open('pairs.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['split','material','index','image','touch'])
        w.writerows(pairs(names))

