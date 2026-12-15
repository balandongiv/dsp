from urllib.request import Request,urlopen
from io import RawIOBase
import zipfile
from pathlib import Path
class Remote(RawIOBase):
 def __init__(self,url):
  self.url=url;self.pos=0
  with urlopen(Request(url,headers={'Range':'bytes=-22'}),timeout=30) as r:
   self.size=int(r.headers['Content-Range'].split('/')[-1])
 def seekable(self):return True
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def tell(self):return self.pos
 def read(self,size=-1):
  if size<0:size=self.size-self.pos
  if size==0:return b''
  end=min(self.size,self.pos+size)-1
  req=Request(self.url,headers={'Range':f'bytes={self.pos}-{end}'})
  with urlopen(req,timeout=60) as r:
   assert r.status==206,(r.status,r.headers)
   cr=r.headers.get('Content-Range');b=r.read()
   assert cr.startswith(f'bytes {self.pos}-'),(cr,self.pos)
  self.pos+=len(b);return b
url='https://zenodo.org/records/3384388/files/6_dB_valve.zip'
with zipfile.ZipFile(Remote(url)) as z:
 names=z.namelist(); print('entries',len(names),names[:8],flush=True)
 for state in ['normal','abnormal']:
  ns=[n for n in names if f'/id_00/{state}/' in n and n.endswith('.wav')]
  if not ns:ns=[n for n in names if f'/{state}/' in n and n.endswith('.wav')]
  for n in ns[:3]:
   p=Path('data_cache')/('mimii_'+state+'_'+Path(n).name)
   p.write_bytes(z.read(n)); print(n,str(p),p.stat().st_size,flush=True)
