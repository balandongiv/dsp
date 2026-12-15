"""Reproduce teaching files from original sources; instructor preparation only.
Run with Python; libarchive-c, SciPy, NumPy and pandas are required.
All output paths are resolved relative to this delivered course package.
"""
from pathlib import Path
import os, subprocess, sys, hashlib, json
from urllib.request import urlretrieve
import libarchive
folder=Path(__file__).resolve().parent
course=folder.parents[1]
work=course.parent
os.chdir(work)
cache=Path('data_cache');cache.mkdir(exist_ok=True)
pre=course/'01_Datasets/prepared';pre.mkdir(exist_ok=True)
for fname,url,metadata in [
 ('K001.rar','https://groups.uni-paderborn.de/kat/BearingDataCenter/K001.rar','paderborn_healthy.json'),
 ('KA01.rar','https://groups.uni-paderborn.de/kat/BearingDataCenter/KA01.rar','paderborn_damaged.json'),
 ('household.zip','https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip','household_week.json')]:
 p=cache/fname
 if not p.exists():urlretrieve(url,p)
 expected=json.loads((pre/metadata).read_text())['original_archive_sha256']
 assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,(fname,'source changed; inspect before proceeding')
with libarchive.file_reader(str(cache/'K001.rar')) as archive:
 for member in archive:
  if member.pathname=='K001/N15_M07_F10_K001_1.mat':
   (cache/'paderborn_sample.mat').write_bytes(b''.join(member.get_blocks()));break
for script in ['prepare_fast_slow.py','prepare_paderborn_more.py','retrieve_mimii_members.py','prepare_mimii.py','validate_prepared.py']:
 subprocess.run([sys.executable,str(folder/script)],check=True)
