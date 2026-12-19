"""EMART MELD-7 audit. Python >=3.10, numpy. No model code imported.
python audit_c.py DATA_DIRECTORY LABEL_CSV AUTHOR_CSV OUTPUT_DIRECTORY [EMART-main.zip]
Place the original three ZIP files in DATA_DIRECTORY. See README.
"""
from pathlib import Path
import csv, hashlib, io, json, math, sys, zipfile
from collections import Counter,defaultdict
import numpy as np
from span_audit import audit as trace

def check(x,msg):
    if not x: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def load(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline='')))
def dump(path,data):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def index(rows,name):
    d={r[name]:r for r in rows};check(len(d)==len(rows)==2610,'duplicate or missing id');return d
def same(x,y):check(abs(x-y)<1e-8,f'{x} != {y}')
def measures(cm):
    tp=cm.diagonal(axis1=-2,axis2=-1)
    n=cm.sum(-1);p=cm.sum(-2)
    f=2*tp/np.maximum(1,n+p)
    return tp.sum(-1)/n.sum(-1),(f*n).sum(-1)/n.sum(-1),f.mean(-1),f
def classify(p1,p2,gt):
    if p1==p2: return '同判'
    if gt==p1:return '对变错'
    if gt==p2:return '错变对'
    return '均错异判'

labels='neutral sadness anger joy surprise fear disgust'.split()
cn='中性 悲伤 愤怒 喜悦 惊讶 恐惧 厌恶'.split()
systems=['A','C','B','author']
names=['EMART-MELD7-Results.zip','EMART-spans-20261218-172425-115080.zip','EMART-C-full-20261218-174822-627733.zip']
pairs=[('A','C'),('C','B'),('A','B'),('C','author'),('B','author')]
def audit(base,ann,ref,out,source=None):
    out.mkdir(exist_ok=True,parents=True)
    paths=[base/k for k in names]
    trace(paths[1],paths[0],ann,out/'span_recheck')
    sp=index(load((out/'span_recheck/全部样本.csv').read_bytes()),'样本ID')
    refrows=index(load(ref.read_bytes()),'instance')
    data={'sha256':{q.name:sha(q.read_bytes()) for q in [*paths,ann,ref]}}
    with zipfile.ZipFile(paths[0]) as z, zipfile.ZipFile(paths[2]) as c:
        check(c.testzip() is None,'C CRC')
        info=json.loads(c.read('run.json'));summ=json.loads(c.read('summary.json'))
        check(all(summ[k]==v for k,v in info.items()),'metadata')
        check(info['mode']=='full' and info['inputs']=='as_released' and info['current_id']==50265,'C design')
        path=info['ab_run']+'/'
        old=json.loads(z.read(path+'summary.json'))
        text=json.loads(z.read('text.json'))
        check(info['trial_sha256']==sha(z.read('emart_trial.py'))==old['script_sha256'],'trial script')
        check(info['script_sha256']==sha(c.read('emart_c.py')),'C script')
        check(info['baseline_csv_sha256']==sha(z.read(path+'predictions.csv')),'A/B CSV')
        check(info['input_run']==old['input'].split('/')[-1] and
          info['tensor_sha256']==[text[k]['sha256'] for k in ['as_released','model_aligned']],'text metadata')
        check(all(old[k]==info[k] for k in ['checkpoint_hashes','gpu','torch','transformers','seed']),'versions/weights')
        for log in (c.read('model.log'),z.read(path+'model.log')):
            check(all('strict load OK '+k in log.decode() for k in ['audio_model','text_model','pred_linear']),'weights')
        if source:
            with zipfile.ZipFile(source) as original:
                for name,h in info['source_hashes'].items():
                    check(sha(original.read('EMART-main/'+name).replace(b'\r\n',b'\n'))==h,'author file '+name)
        ab=index(load(z.read(path+'predictions.csv')),'instance')
        cc=index(load(c.read('predictions_C.csv')),'instance')
        check(cc.keys()==ab.keys()==sp.keys()==refrows.keys(),'ID mismatch')
        replay=load(c.read('replay.csv'))
        check(len(replay)==64 and len(set(info['replay_ids']))==32 and
          {(q['id'],q['variant']) for q in replay}=={(k,s) for k in info['replay_ids'] for s in ['as_released','model_aligned']},'replay coverage')
        check(all(q['original']==q['replayed']==ab[q['id']][q['variant']] and float(q['max_abs_prob_diff'])==0 for q in replay),'replay drift')
        check(summ['replay_max_probability_difference']==0,'replay summary')
        data['checks']={'replays':64,'max_abs_diff':0,'source_checked':bool(source),'gpu':info['gpu'],'script':info['script_sha256']}
    dialogues=sorted(set(int(k.split('_')[0][3:]) for k in cc));pos={v:i for i,v in enumerate(dialogues)}
    cube=np.zeros((len(pos),4,7,7),dtype=np.int64)
    records=[]; by=defaultdict(list)
    for k,o in sp.items():
        a,c,refrow=ab[k],cc[k],refrows[k]
        y=a['truth'];di=int(k.split('_')[0][3:]);ui=int(k.split('utt')[1])
        check(y==c['truth']==refrow['ground_truth_label'] and a['author']==c['author']==refrow['pred_label'],'truth/reference '+k)
        check(a['as_released']==c['A'] and a['model_aligned']==c['B'],'A/B '+k)
        check(c['C_start']==o['B起点'] and c['C_end_exclusive']==o['B终点不含'] and
              c['A_span']==('earlier' if o['A所选范围']=='旧句' else 'current'),'boundaries '+k)
        rec={'id':k,'truth':y,'dialogue':di,'utterance':ui,'speaker':o['说话人'],'group':o['分组'],'selected':o['A选中ID'],
             'old_label':o['A选中句标签'],'a_start':int(o['A起点']),'a_end':int(o['A终点不含']),
             'c_start':int(c['C_start']),'c_end':int(c['C_end_exclusive']),'distinct':int(o['三句标签互异']),
             'nearest':o['最近旧句标签'],'seconds':float(a['seconds'])}
        for i,tag in enumerate(systems):
            rec[tag]=c[tag]
            cube[pos[di],i,labels.index(y),labels.index(c[tag])]+=1
        for tag,prefix,raw in [('A','as_released',a),('C','C',c),('B','model_aligned',a)]:
            pp=[float(raw[prefix+'_'+key]) for key in labels]
            order=sorted(range(7),key=lambda i:-pp[i])
            check(all(0<=v<=1 for v in pp) and abs(sum(pp)-1)<1e-5 and labels[order[0]]==rec[tag],'probabilities '+k)
            rec[tag+'_second']=labels[order[1]]
            rec[tag+'_gap']=pp[order[0]]-pp[order[1]]
            for j,label in enumerate(labels):rec[tag+'_'+label]=pp[j]
        for m,n in pairs:rec[m+'_'+n]=classify(c[m],c[n],y)
        rec['swapped_top_two']=int(c['C']!=c['B'] and c['C']==rec['B_second'] and c['B']==rec['C_second'])
        rec['common_ref_diff']=int(c['C']==c['B']!=c['author'])
        records.append(rec)
        for group in ['all',c['A_span'],rec['group']]:by[group].append(rec)
        if rec['distinct']:by['three'].append(rec)
    data['n']=len(records);data['d']=len(pos);data['groups']={}
    for name,rr in by.items():
        rs={};data['groups'][name]=rs
        rs['n']=len(rr);rs['dialogues']=len(set(r['dialogue'] for r in rr))
        for tag in systems:
            cm=np.zeros((7,7),dtype=int)
            for r in rr:cm[labels.index(r['truth']),labels.index(r[tag])]+=1
            acc,wf,mf,f=measures(cm); tp=cm.diagonal()
            agreement=sum(r[tag]==r['author'] for r in rr)
            rs[tag]=dict(correct=int(tp.sum()),acc=float(acc),wf=float(wf),mf=float(mf),f=f.tolist(),cm=cm.tolist(),
                pr=(tp/np.maximum(cm.sum(0),1)).tolist(),rec=(tp/np.maximum(cm.sum(1),1)).tolist(),
                same=agreement,agree=agreement/len(rr),matches_old=sum(r[tag]==r['old_label'] for r in rr),
                matches_nearest=sum(r[tag]==r['nearest'] for r in rr))
            if name in ['all','current','earlier']:
                obj=summ['metrics'][name][tag]
                check(obj['n']==len(rr) and cm.tolist()==[[obj['confusion_rows_true_cols_pred'][i][j] for j in labels] for i in labels],'counts '+tag)
                for x,key in [(acc,'accuracy_pct'),(wf,'weighted_f1_pct'),(agreement/len(rr),'agreement_with_author_pct')]:same(100*x,obj[key])
        for m,n in pairs:
            vals=Counter(r[m+'_'+n] for r in rr)
            changes=dict(change=len(rr)-vals['同判'],corrected=vals['错变对'],lost=vals['对变错'],
                     accuracy_delta_pp=100*(rs[n]['acc']-rs[m]['acc']),weighted_f1_delta_pp=100*(rs[n]['wf']-rs[m]['wf']))
            if name in ['all','current','earlier'] and n!='author':
                for x,v in changes.items():same(v,summ['metrics'][name][m+'_to_'+n][x])
            rs[m+'_'+n]={**changes,'both_wrong_changed':vals['均错异判']}
    counts=np.random.default_rng(2026).multinomial(len(pos),np.ones(len(pos))/len(pos),size=10000)
    samples=(counts.astype(float)@cube.reshape(len(pos),-1).astype(float)).reshape(-1,4,7,7)
    metrics=measures(samples);ci={}
    for m,n in pairs:
        # Each replicate includes the same sampled dialogues for all 4 systems.
        ci[m+'_'+n]={k:np.percentile(100*(v[:,systems.index(n)]-v[:,systems.index(m)]),[2.5,97.5]).tolist() for k,v in zip(['acc','wf','mf'],metrics)}
    data['ci']=ci
    dif=[r for r in records if r['B']!=r['C']]
    common=[r for r in records if r['common_ref_diff']]
    data['diagnostics']=dict(swapped_top_two=sum(r['swapped_top_two'] for r in dif),cb_dialogues=len(set(r['dialogue'] for r in dif)),
      cb_by_label=dict(Counter(r['truth'] for r in dif)),common=len(common),common_ref_only=sum(r['truth']==r['author'] for r in common),
      common_model_only=sum(r['truth']==r['C'] for r in common),common_both_wrong=sum(r['truth'] not in [r['C'],r['author']] for r in common),
      common_change=sum(r['C']==r['B']!=r['A'] for r in records),both_shifted=sum(r['C']!=r['A'] and r['B']!=r['A'] for r in records),
      prob_gap={k:float(np.median([r[k+'_gap'] for r in dif])) for k in 'CB'})
    data['labels']=labels;data['cn']=cn
    dump(out/'all.csv',records);dump(out/'C_vs_B.csv',dif);dump(out/'shared_disagreements.csv',common)
    (out/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    allg=data['groups']['all']
    print('VERIFIED',data['checks'],len(records),len(pos),ci,data['diagnostics'])
    for name,x in data['groups'].items():print(name, x['n'],[x[k]['correct'] for k in systems],x['A_C'],x['C_B'])
    print('A to C relative to A to B',allg['A_C']['weighted_f1_delta_pp']/allg['A_B']['weighted_f1_delta_pp'])
if __name__=='__main__':audit(*map(Path,sys.argv[1:]))

