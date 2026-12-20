import struct,zlib
from pathlib import Path
def read_record(f):
    h=f.read(30)
    if not h:return None
    sig,ver,flag,method,_,_,crc,size,raw,n,e=struct.unpack('<4s5H3I2H',h)
    assert sig==b'PK\x03\x04' and size<2000000 and raw<10000000 and not flag&8
    name=f.read(n).decode()
    f.read(e)
    data=f.read(size)
    if method==8:data=zlib.decompress(data,-15)
    assert len(data)==raw and zlib.crc32(data)==crc
    return name,data
if __name__=='__main__':
    for p in ('sample.bin','image.bin'):
        with open(p,'rb') as f:
            name,data=read_record(f)
            print(name,len(data),data[:140])
