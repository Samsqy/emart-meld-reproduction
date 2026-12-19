"""Read-only audit of MELD-7 A/B and reconstructed spans. Python 3.10+, standard library.
python span_audit.py EMART-spans-20261218-172425-115080.zip EMART-MELD7-Results.zip meld_labels.csv output
"""
import csv,sys,io,json,zipfile,hashlib
from pathlib import Path
from collections import Counter,defaultdict

def check(cond, msg):
    if not cond: raise ValueError(msg)
def unique(content, key):
    entries=list(csv.DictReader(io.StringIO(content.decode('utf-8-sig'),newline='')))
    d={key(x):x for x in entries}
    check(len(entries)==len(d)==2610, 'ID 重复或缺失')
    return d
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(zsp, zpred, ann, dest):
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zsp) as z, zipfile.ZipFile(zpred) as other:
        check(z.testzip() is None and other.testzip() is None,'CRC')
        s=json.loads(z.read('spans.json'))
        t=unique(z.read('spans.csv'),lambda r:r['样本ID'])
        pre=s['run']+'/'
        pred=unique(other.read(pre+'predictions.csv'),lambda r:r['instance'])
        run=json.loads(other.read(pre+'summary.json'))
        check(run['input'].split('/')[-1]==s['input'] and run['mode']=='full','输入或推理批次不一致')
    lab=unique(ann.read_bytes(),lambda r:f"dia{r['Dialogue_ID']}_utt{r['Utterance_ID']}")
    check(set(run['sample_ids'])==t.keys()==pred.keys()==lab.keys(),'三份清单的 ID 不同')
    # Width is the number of content tokens in the B span, including [Current] and <SELF>.
    width={k:int(v['B终点不含'])-int(v['B起点']) for k,v in t.items()}
    history=defaultdict(list); joined=[]
    for k in sorted(lab,key=lambda x:(int(lab[x]['Dialogue_ID']),int(lab[x]['Utterance_ID']))):
        v,r,p=lab[k],t[k],pred[k]
        speaker=v['Speaker']; prev=history[v['Dialogue_ID']]
        # The official test set contains gaps in dialogues 93 and 108. Use observed rows.
        check(not prev or int(v['Utterance_ID'])>int(lab[prev[-1]]['Utterance_ID']),k+' 序号未递增')
        gt,a,b,o=[r[name] for name in ['真实标签','A预测','B预测','作者预测']]
        check(gt==v['Emotion'] and (gt,a,b,o)==tuple(p[s] for s in ['truth','as_released','model_aligned','author']),k+' 预测不一致')
        check(int(r['AB改判'])==int(p['different'])==int(a!=b) and int(r['B与作者分歧'])==int(b!=o),k+' 标记不一致')
        x,y,u,e,n,h=[int(r[name]) for name in ['A起点','A终点不含','B起点','B终点不含','有效token数','窗口内同人历史发言数']]
        check(0<x<y<=e==n-1 and 0<u<e and n<=128,k+' 边界异常')
        # RoBERTa, MELD preprocessing in commit 03cbe426: previous segments omit
        # [Current] + following space, add trailing space, then </s></s> + space.
        # Thus a previous utterance adds width+2 tokens. Verify against every observed boundary.
        window=[]; total=width[k]+2
        for q in reversed(prev):
            if total+width[q]+2>128:break
            total+=width[q]+2
            window.insert(0,q)
        same=[q for q in window if lab[q]['Speaker']==speaker]
        check(total==n and u==1+sum(width[q]+2 for q in window) and h==len(same),k+' 窗口不一致')
        if same:
            target=same[0]
            expected=1+sum(width[q]+2 for q in window[:window.index(target)])
            check((x,y)==(expected,expected+width[target]-1) and y<=u and r['A所选范围']=='旧句',k+' 旧句不符')
        else:
            target=k
            check((x,y)==(u+2,e) and r['A所选范围']=='当前句',k+' 当前句不符')
        # Second reconstruction uses only the retained same-speaker count.
        allself=[q for q in prev if lab[q]['Speaker']==speaker]
        check(target==(allself[-h] if h else k),k+' 历史归属不符')
        latest=same[-1] if same else ''
        old=lab[target]['Emotion']; near=lab[latest]['Emotion'] if latest else ''
        group='当前句' if not h else '旧句同标签' if old==gt else '旧句异标签'
        case='首次发言' if not allself else '同人旧句在窗口内' if h else '同人旧句未保留'
        joined.append({'样本ID':k,'分组':group,'说话人':speaker,'历史情况':case,'A选中ID':target,'A选中句标签':old,
            '向前回溯话语数':len(prev)-prev.index(target) if h else 0,'窗口内最近同人旧句ID':latest,
            '最近旧句标签':near,'三句标签互异':int(bool(h) and len({old,near,gt})==3),
            '真实标签':gt,'A预测':a,'B预测':b,'作者预测':o,'A正确':int(a==gt),'B正确':int(b==gt),
            '净增正确':int(b==gt)-int(a==gt),'A符合旧标签':int(a==old) if h else '', 'B符合旧标签':int(b==old) if h else '',
            **r})
        prev.append(k)
    def stats(rr):
        nn=len(rr)
        def count(key):return sum(int(row[key]) for row in rr)
        corrected=sum(row['净增正确']==1 for row in rr);lost=sum(row['净增正确']==-1 for row in rr)
        return dict(n=nn,A_correct=count('A正确'),B_correct=count('B正确'),changed=count('AB改判'),corrected=corrected,
            lost=lost,different_from_author=count('B与作者分歧'),net=corrected-lost,change_pct=round(100*count('AB改判')/nn,4))
    for key,values in s['groups'].items():
        check(stats([r for r in joined if r['A所选范围']==key])==values,key+' 汇总对不上')
    sums={k:stats([r for r in joined if r['分组']==k]) for k in ['旧句异标签','旧句同标签','当前句']}
    diff=[r for r in joined if r['分组']=='旧句异标签']
    three=[r for r in joined if r['三句标签互异']]
    matches=lambda group,labels:{tag:{x:sum(r[tag]==r[x] for r in group) for x in labels} for tag in ['A预测','B预测','作者预测']}
    summary={'input_sha256':{x.name:digest(x) for x in (zsp,zpred,ann)},'experiment':s,'groups':sums,
        'dialogues':len(history),'N':len(joined),'history_counts':dict(Counter(x['历史情况'] for x in joined)),
        'old_vs_current':matches(diff,['A选中句标签','真实标签']),'distinct_n':len(three),
        'distinct':matches(three,['A选中句标签','最近旧句标签','真实标签'])}
    for name,rs in [('全部样本',joined),('旧句异标签',diff),('三句标签互异',three)]:
        with (dest/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(joined[0]))
            wr.writeheader();wr.writerows(rs)
    (dest/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('input_sha256','experiment')},ensure_ascii=False,indent=2))
if __name__=='__main__':
    audit(*map(Path, sys.argv[1:]))

