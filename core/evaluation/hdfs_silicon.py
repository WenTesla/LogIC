# 允许直接以 `python core/.../xxx.py` 运行
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv,json,time,hashlib,getpass,os
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from core import prompts as p
from config import HDFS_OUTPUT_ROOT as ROOT
model='Qwen/Qwen3.8-27B'
key=os.getenv('SILICONFLOW_API_KEY') or getpass.getpass('Key: ')
out=ROOT/'qwen38_27b'
out.mkdir(exist_ok=True)
idx={}
rows=[]
with (ROOT/'grouped_logs.csv').open(encoding='utf-8-sig',newline='') as f:
 for r in csv.DictReader(f):
  t=r['Templates']
  rows.append((idx.setdefault(t,len(idx)),int(r['Label'])))
print(len(rows),len(idx),sum(y for i,y in rows))
def predict(job):
 name,i,data,h=job
 for a in range(5):
  try:
   req=Request('https://api.siliconflow.cn/v1/chat/completions',data,{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
   with urlopen(req,timeout=60) as resp: obj=json.load(resp)
   v=json.loads(obj['choices'][0]['message']['content'])
   if type(v)!=dict or list(v)!=['status'] or type(v['status'])!=int or v['status'] not in (0,1): raise ValueError()
   return dict(hash=h,name=name,i=i,status=v['status'],usage=obj['usage'],model=obj.get('model'))
  except HTTPError as e:
   print(e.code,e.read().decode(errors='replace').replace(key,'***')[:200])
   if e.code<500 and e.code!=429: raise
  except Exception as e: print(type(e).__name__)
  time.sleep(2**a)
 raise RuntimeError('retry failed')
cache=out/'requests.jsonl'
done={r['hash']:r for r in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
jobs=[]
for name,s in zip(['zero','v1','v2'],[p.Zero_Shot_System_Instruction,p.HDFS_System_Instruction,p.HDFS_System_Instruction_V2]):
 for t,i in idx.items():
  data=json.dumps(dict(model=model,enable_thinking=False,temperature=0,max_tokens=32,response_format={'type':'json_object'},messages=[dict(role='system',content=s),dict(role='user',content=t)])).encode()
  jobs.append((name,i,data,hashlib.sha256(data).hexdigest()))
todo=[j for j in jobs if j[3] not in done]
with cache.open('a') as f:
 def save(r):
  done[r['hash']]=r
  print(json.dumps(r),file=f,flush=True)
  if len(done)%50==0: print(len(done))
 if todo: 
  r=predict(todo.pop(0));save(r);print(r)
 with ThreadPoolExecutor(6) as pool:
  for r in pool.map(predict,todo): save(r)
summary={}
for name in ['zero','v1','v2']:
 rs={i:done[h] for n,i,d,h in jobs if name==n}
 c=[0]*4
 with (out/(name+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['row_index','Label','status'])
  for k,(i,y) in enumerate(rows):
   z=rs[i]['status'];c[y*2+z]+=1;w.writerow([k,y,z])
 tn,fp,fn,tp=c
 summary[name]=dict(tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(rows),precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),tokens=[sum(r['usage'][k] for r in rs.values()) for k in ['prompt_tokens','completion_tokens']])
print(summary)
(out/'metrics.json').write_text(json.dumps(summary,indent=2))
