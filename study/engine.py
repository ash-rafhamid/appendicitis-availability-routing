"""Twelve-family nested voting/gating experiment. Importing does not run it."""
from __future__ import annotations
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl'))
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import argparse, itertools, json, sqlite3, sys, time, warnings, importlib.metadata, zlib
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import StratifiedKFold,ParameterSampler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import paper_components as c

SEED=20261021
c.SEED=SEED
OUT=ROOT/'results'
DATA=ROOT/'data'
BRANCHES=['full','clinical']
MODES=['reference','tuned']
PRIMARY='tuned__gate_selected_vote'
save,read,sha,canon,table=c.save,c.read,c.sha,c.canon,c.table

def registry():
    """Paper grid plus earlier RF/XGB regularization candidates, both branches."""
    base=c.registry();known={r['id']:r for r in base}
    spaces={
      'RF':dict(n_estimators=[200,300],max_depth=[4,7,None],min_samples_leaf=[2,4,8],max_features=['sqrt',.5,1.],ccp_alpha=[0.,.002]),
      'XGB':dict(n_estimators=[150,300],max_depth=[1,2,3,4],min_child_weight=[3,8,15],learning_rate=[.025,.05],
          subsample=[.7,1.],colsample_bytree=[.7,1.],reg_alpha=[0.,.1,1.],reg_lambda=[5.,10.,20.],gamma=[0.,.5])}
    refs,_=c.definitions()
    for j,family in enumerate(['RF','XGB']):
        defaults=dict(n_estimators=200,max_depth=None,min_samples_leaf=1,max_features='sqrt') if family=='RF' else dict(
          n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=3,subsample=.8,colsample_bytree=.8,reg_lambda=5.)
        settings=[{}]+list(ParameterSampler(spaces[family],n_iter=8,random_state=SEED+2300+j))
        for change in settings:
            params={**refs[family],**defaults,**change};spec=dict(family=family,params=params);sid=c.text_sha(spec)[:20]
            if sid not in known:known[sid]=dict(**spec,id=sid,roles=[])
            known[sid]['roles'].append('prior_regularization')
    return list(known.values())

def sources():
    config=read(DATA/'inputs.json');frame=pd.read_csv(DATA/'development.csv')
    x=frame[config['features']].copy();y=frame[config['target']].to_numpy(int)
    assert frame.record_key.is_unique and set(y)=={0,1}
    for col in x:
        if col not in c.b.NUMERIC:x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    return frame,x,y,config

def external_features(config):
    frame=pd.read_csv(DATA/'hospital_test_features.csv');x=frame[config['features']].copy()
    assert config['target'] not in frame and frame.record_key.is_unique
    for col in x:
        if col not in c.b.NUMERIC:x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    return frame,x

def plans(y):
    result=[dict(name=f'outer{k}',train=tr.tolist(),test=te.tolist()) for k,(tr,te) in enumerate(
       StratifiedKFold(5,shuffle=True,random_state=SEED+201).split(y,y))]
    return result+[dict(name='final',train=list(range(len(y))),test=[])]

def register(y,config):
    OUT.mkdir(exist_ok=True)
    protocol=dict(version='gated12-430-v1',seed=SEED,python=sys.version,
      packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','imbalanced-learn','xgboost','joblib','threadpoolctl']},
      source_hashes={n:sha(ROOT/n) for n in ['engine.py','paper_components.py','legacy_components.py','protocol.md']},
      data_hashes={n:sha(DATA/n) for n in ['development.csv','hospital_test_features.csv','hospital_test_labels.csv','inputs.json','historical_gate_predictions.csv','provenance.json']},
      registry=registry(),contexts=plans(y),inputs=config,inner_folds=5,outer_folds=5,
      planned_inner_fits=len(registry())*2*5*6,primary=PRIMARY,
      candidate_selection='Inner development only; accuracy primary, AUC/Brier tie-break; AUC alternative separately labelled.',
      limitation='Reused cohorts, exploratory; test labels and errors have informed earlier project hypotheses.')
    protocol=canon(protocol);path=OUT/'registration.json'
    if path.exists():assert read(path)['protocol']==protocol,'Code, data or environment changed. Use a separate results directory.'
    else:save(path,dict(registered_utc=c.now(),protocol=protocol))
    save(OUT/'registry.json',protocol['registry']);save(OUT/'contexts.json',protocol['contexts'])
    return protocol

def blob(a,dtype):return zlib.compress(np.asarray(a,dtype=dtype).tobytes())
def unblob(a,dtype):return np.frombuffer(zlib.decompress(a),dtype=dtype)
def key_metrics(m,criterion):
    return (-m['mean_'+criterion],-m['mean_'+('accuracy' if criterion=='auroc' else 'auroc')],m['mean_brier'])

def stack_fit(z,y,ids):
    scaler=StandardScaler().fit(z)
    model=LogisticRegression(C=.3,max_iter=2000,random_state=SEED).fit(scaler.transform(z),y)
    return dict(scaler=scaler,model=model,training_ids=list(map(int,ids)),C=.3)
def stack_predict(bundle,z):return bundle['model'].predict_proba(bundle['scaler'].transform(z))[:,1]
def stack_crossfit(z,y,ids,folds):
    p=np.empty(len(y));audits=[]
    for tr,va in folds:
        fitted=stack_fit(z[tr],y[tr],ids[tr]);p[va]=stack_predict(fitted,z[va])
        audits.append(dict(train=ids[tr].tolist(),valid=ids[va].tolist()))
    return stack_fit(z,y,ids),p,(p>.5).astype(int),audits

class Runner:
    def __init__(self,x,y,config,out=None):
        self.x,self.y,self.config=x,np.asarray(y,int),config;self.out=Path(out or OUT)
        self.out.mkdir(exist_ok=True);self.specs=registry();self.byid={r['id']:r for r in self.specs}
        self.db=sqlite3.connect(self.out/'checkpoint.sqlite')
        self.db.executescript('''CREATE TABLE IF NOT EXISTS fits(context TEXT,branch TEXT,fold INT,spec TEXT,p BLOB,label BLOB,metrics TEXT,seconds REAL,prep_key TEXT,warnings TEXT,PRIMARY KEY(context,branch,fold,spec));
          CREATE TABLE IF NOT EXISTS preparations(key TEXT PRIMARY KEY,detail TEXT);''')
        self.preps={};self.models={};self.started=time.monotonic();self.lastlog=0.
    def log(self,message):
        line=c.now()+' '+message;print(line,flush=True)
        with (self.out/'run.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
    def prepare(self,ids,branch):
        cols=self.config['branches'][branch];key=c.text_sha(dict(ids=ids.tolist(),columns=cols))
        if key not in self.preps:
            bundle,a,y,detail=c.prepare(self.x.iloc[ids][cols],self.y[ids],ids,'none')
            detail['branch']=branch
            self.db.execute('INSERT OR REPLACE INTO preparations VALUES (?,?)',(key,json.dumps(canon(detail))))
            self.preps[key]=(bundle,a,y)
        return key,self.preps[key]
    def fit(self,ids,branch,sid):
        key,(bundle,a,y)=self.prepare(ids,branch);model=c.classifier(self.byid[sid])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(a,y)
        ws=[dict(category=type(w.message).__name__,message=str(w.message)) for w in caught]
        return {**bundle,'model':model,'training_ids':ids.tolist(),'spec':self.byid[sid],'prep_key':key,'warnings':ws}
    def search(self,name,ids):
        folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED+11).split(ids,self.y[ids]))
        save(self.out/f'{name}_inner_folds.json',dict(training_ids=ids.tolist(),folds=[dict(train=ids[tr].tolist(),valid=ids[va].tolist()) for tr,va in folds]))
        for k,(tr,va) in enumerate(folds):
            for branch in BRANCHES:
                for spec in self.specs:
                    sid=spec['id']
                    if self.db.execute('SELECT 1 FROM fits WHERE context=? AND branch=? AND fold=? AND spec=?',(name,branch,k,sid)).fetchone():continue
                    start=time.monotonic();model=self.fit(ids[tr],branch,sid);p,label=c.predict(model,self.x.iloc[ids[va]])
                    # Persist full precision; scores are subsequently recomputed from these vectors.
                    met=c.metrics(self.y[ids[va]],p,label)
                    self.db.execute('INSERT INTO fits VALUES (?,?,?,?,?,?,?,?,?,?)',
                      (name,branch,k,sid,blob(p,'float64'),blob(label,'uint8'),json.dumps(met),time.monotonic()-start,model['prep_key'],json.dumps(model['warnings'])))
                    if time.monotonic()-self.lastlog>35:
                        self.db.commit();count=self.db.execute('SELECT COUNT(*) FROM fits').fetchone()[0]
                        self.log(f'{name}: {count} inner fits saved; {(time.monotonic()-self.started)/60:.1f} minutes');self.lastlog=time.monotonic()
                self.db.commit()
        return folds
    def oof(self,name,ids,folds):
        arrays={};ranking=[];exports={'row_id':ids};labels={'row_id':ids}
        for branch in BRANCHES:
            for spec in self.specs:
                sid=spec['id'];p=np.empty(len(ids));pred=np.empty(len(ids),int);mets=[]
                for k,(_,va) in enumerate(folds):
                    row=self.db.execute('SELECT p,label,metrics FROM fits WHERE context=? AND branch=? AND fold=? AND spec=?',(name,branch,k,sid)).fetchone()
                    assert row is not None;p[va]=unblob(row[0],'float64');pred[va]=unblob(row[1],'uint8');mets.append(json.loads(row[2]))
                arrays[branch,sid]=(p,pred);exports[branch+'__'+sid]=p;labels[branch+'__'+sid]=pred
                ranking.append(dict(branch=branch,spec_id=sid,family=spec['family'],roles=','.join(spec['roles']),
                    **{f'mean_{metric}':float(np.mean([v[metric] for v in mets])) for metric in ['accuracy','auroc','brier']}))
        table(self.out/f'{name}_base_oof_scores.csv',exports);table(self.out/f'{name}_base_oof_labels.csv',labels)
        table(self.out/f'{name}_base_ranking.csv',ranking)
        return arrays,ranking
    def choose(self,name,ids,folds):
        arrays,ranking=self.oof(name,ids,folds);yy=self.y[ids];available=self.x.iloc[ids].AppendixDiameter.notna().to_numpy()
        options={};scores={'row_id':ids};labels={'row_id':ids};arms={};stackers={};ensemble_rows=[]
        def assess(p,pred):
            values=[c.metrics(yy[va],p[va],pred[va]) for _,va in folds]
            return {f'mean_{metric}':float(np.mean([v[metric] for v in values])) for metric in ['accuracy','auroc','brier']}
        def add(key,definition,p,pred):
            result={**definition,**assess(p,pred)};options[key]=result;scores[key]=p;labels[key]=pred
        def branch_vote(branch,members,kind):
            pp=np.column_stack([arrays[branch,sid][0] for sid in members]);ll=np.column_stack([arrays[branch,sid][1] for sid in members])
            return c.vote(kind,pp,ll)
        for mode,criterion in [('reference','accuracy'),('tuned','accuracy'),('tuned','auroc')]:
            arm=mode if criterion=='accuracy' else mode+'_auc';armmeta={};bestvotes={}
            for branch in BRANCHES:
                chosen=[]
                for family in c.FAMILIES:
                    group=[r for r in ranking if r['branch']==branch and r['family']==family and
                        (mode=='tuned' or 'reference' in self.byid[r['spec_id']]['roles'])]
                    winner=min(group,key=lambda r:(*key_metrics(r,criterion),r['spec_id']));chosen.append(winner)
                chosen=sorted(chosen,key=lambda r:(*key_metrics(r,criterion),r['family'],r['spec_id']))
                top=[r['spec_id'] for r in chosen[:5]];choices=[]
                for count in range(2,6):
                    for subset in itertools.combinations(range(5),count):
                        members=[top[i] for i in subset]
                        for kind in ['soft','hard']:
                            p,pred=branch_vote(branch,members,kind);result=assess(p,pred)
                            result.update(members=members,kind=kind,subset=[i+1 for i in subset])
                            choices.append(result);ensemble_rows.append(dict(arm=arm,branch=branch,**result))
                best=min(choices,key=lambda r:(*key_metrics(r,criterion),len(r['members']),r['kind']!='soft',r['subset']))
                bestvotes[branch]=best;armmeta[branch]=dict(chosen=chosen,top5=top,selected_vote=best)
                if criterion=='accuracy':
                    for chosenrow in chosen:
                        sid=chosenrow['spec_id'];p,pred=arrays[branch,sid]
                        add(f'{arm}__{branch}_single_{chosenrow["family"]}',dict(kind='single',branch=branch,members=[sid],score_type='probability'),p,pred)
            arms[arm]=armmeta
            def gate(variant,left,right):
                lp,ll=branch_vote('full',left['members'],left['kind']);rp,rl=branch_vote('clinical',right['members'],right['kind'])
                p=np.where(available,lp,rp);pred=np.where(available,ll,rl)
                add(f'{arm}__{variant}',dict(kind='gate',full=left,clinical=right,
                    score_type='probability' if left['kind']==right['kind']=='soft' else 'possibly_mixed_vote_scores'),p,pred)
            gate('gate_selected_vote',bestvotes['full'],bestvotes['clinical'])
            full,clinical=armmeta['full']['top5'],armmeta['clinical']['top5']
            for kind in ['soft','hard']:
                if criterion=='auroc' and kind=='hard':continue
                gate('gate_all5_'+kind,dict(members=full,kind=kind),dict(members=clinical,kind=kind))
                pp=np.column_stack([arrays[b,sid][0] for b in BRANCHES for sid in armmeta[b]['top5']])
                ll=np.column_stack([arrays[b,sid][1] for b in BRANCHES for sid in armmeta[b]['top5']])
                p,pred=c.vote(kind,pp,ll)
                members=[[b,sid] for b in BRANCHES for sid in armmeta[b]['top5']]
                add(f'{arm}__ordinary_same10_{kind}',dict(kind='vote',voting=kind,members=members,
                    score_type='probability' if kind=='soft' else 'positive_vote_fraction'),p,pred)
            if criterion=='auroc':continue
            gate('gate_top2_soft',dict(members=full[:2],kind='soft'),dict(members=clinical[:2],kind='soft'))
            rf={b:[next(r['spec_id'] for r in armmeta[b]['chosen'] if r['family']==f) for f in ['RF','XGB']] for b in BRANCHES}
            gate('gate_rf_xgb_soft',dict(members=rf['full'],kind='soft'),dict(members=rf['clinical'],kind='soft'))
            members=[[b,sid] for b in BRANCHES for sid in rf[b]]
            p,pred=c.vote('soft',np.column_stack([arrays[b,sid][0] for b,sid in members]),np.column_stack([arrays[b,sid][1] for b,sid in members]))
            add(f'{arm}__ordinary_same4_soft',dict(kind='vote',voting='soft',members=members,score_type='probability'),p,pred)
            for branch in BRANCHES:
                best=bestvotes[branch];p,pred=branch_vote(branch,best['members'],best['kind'])
                add(f'{arm}__{branch}_selected_vote',dict(kind='branch_vote',branch=branch,members=best['members'],voting=best['kind'],subset=best['subset'],
                    score_type='probability' if best['kind']=='soft' else 'positive_vote_fraction'),p,pred)
            members=[[b,sid] for b in BRANCHES for sid in armmeta[b]['top5']]
            z=np.column_stack([arrays[b,sid][0] for b,sid in members]);stack,p,pred,ledger=stack_crossfit(z,yy,ids,folds)
            key=f'{arm}__ordinary_same10_stack';stackers[key]=stack
            add(key,dict(kind='stack',members=members,meta_folds=ledger,score_type='probability',C=.3),p,pred)
        assert len(options)==73
        select=lambda names:min(names,key=lambda k:(*key_metrics(options[k],'accuracy'),k))
        gated=[k for k,v in options.items() if v['kind']=='gate']
        selected=dict(PRIMARY_GATE=PRIMARY,GATE_TRAIN_SELECTED=select(gated),OVERALL_TRAIN_SELECTED=select(list(options)))
        lock=dict(context=name,training_ids=ids.tolist(),created_utc=c.now(),arms=arms,options=options,selected=selected,
            engine_sha=sha(ROOT/'engine.py'),selection_uses='development inner predictions only')
        path=self.out/f'{name}_selection_lock.json'
        if path.exists():
            old=read(path);assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in canon(lock).items() if k!='created_utc'};lock=old
        else:save(path,lock)
        table(self.out/f'{name}_inner_scores.csv',scores);table(self.out/f'{name}_inner_labels.csv',labels)
        table(self.out/f'{name}_branch_voting_search.csv',ensemble_rows)
        return lock,stackers
    def refit_and_predict(self,name,ids,test,test_ids,lock,stackers):
        path=self.out/f'{name}_models.joblib'
        required=set()
        for option in lock['options'].values():
            if option['kind']=='gate':
                for b in BRANCHES:required.update((b,sid) for sid in option[b]['members'])
            elif option['kind'] in ['single','branch_vote']:required.update((option['branch'],sid) for sid in option['members'])
            else:required.update(map(tuple,option['members']))
        if path.exists():
            saved=joblib.load(path);assert saved['lock']==lock
        else:
            models={b+'__'+sid:self.fit(ids,b,sid) for b,sid in sorted(required)}
            saved=dict(lock=lock,models=models,stackers=stackers,features=self.config['features'],config=self.config)
            joblib.dump(saved,path,compress=3)
        values={key:c.predict(model,test) for key,model in saved['models'].items()}
        scores,labels=infer_from_members(saved,values,test.AppendixDiameter.notna().to_numpy(),test_ids)
        member_scores={'row_id':test_ids,**{k:v[0] for k,v in values.items()}}
        member_labels={'row_id':test_ids,**{k:v[1] for k,v in values.items()}}
        files={f'{name}_scores_frozen.csv':scores,f'{name}_labels_frozen.csv':labels,
            f'{name}_member_scores.csv':member_scores,f'{name}_member_labels.csv':member_labels}
        for filename,content in files.items():
            tmp=self.out/(filename+'.tmp');table(tmp,content);dest=self.out/filename
            if dest.exists():assert sha(dest)==sha(tmp),'Resume changed frozen predictions';tmp.unlink()
            else:tmp.replace(dest)
        freeze=self.out/f'{name}_freeze.json'
        proof=dict(context=name,lock_sha=sha(self.out/f'{name}_selection_lock.json'),model_sha=sha(path),
            score_sha=sha(self.out/f'{name}_scores_frozen.csv'),label_sha=sha(self.out/f'{name}_labels_frozen.csv'),
            training_ids=ids.tolist(),prediction_ids=list(map(int,test_ids)),created_utc=c.now(),external_labels_parsed_in_engine=False)
        if freeze.exists():
            old=read(freeze);assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in proof.items() if k!='created_utc'}
        else:save(freeze,proof)
        self.db.commit();return scores,labels

def infer_from_members(saved,values,available,row_ids):
    lock=saved['lock'];scores={'row_id':row_ids};labels={'row_id':row_ids}
    def branch(b,spec):return c.vote(spec['kind'],np.column_stack([values[b+'__'+sid][0] for sid in spec['members']]),
        np.column_stack([values[b+'__'+sid][1] for sid in spec['members']]))
    for name,option in lock['options'].items():
        kind=option['kind']
        if kind=='gate':
            lp,ll=branch('full',option['full']);rp,rl=branch('clinical',option['clinical'])
            p,pred=np.where(available,lp,rp),np.where(available,ll,rl)
        elif kind=='single':p,pred=values[option['branch']+'__'+option['members'][0]]
        elif kind=='branch_vote':p,pred=branch(option['branch'],dict(members=option['members'],kind=option['voting']))
        else:
            pp=np.column_stack([values[b+'__'+sid][0] for b,sid in option['members']])
            ll=np.column_stack([values[b+'__'+sid][1] for b,sid in option['members']])
            if kind=='stack':p=stack_predict(saved['stackers'][name],pp);pred=(p>.5).astype(int)
            else:p,pred=c.vote(option['voting'],pp,ll)
        scores[name]=p;labels[name]=pred
    for alias,key in lock['selected'].items():scores[alias]=scores[key];labels[alias]=labels[key]
    return scores,labels

def predict_patients(frame,artifact=None,procedure='PRIMARY_GATE'):
    saved=joblib.load(artifact or OUT/'final_models.joblib');missing=set(saved['features'])-set(frame)
    if missing:raise ValueError('Supply these input columns (explicit missing values allowed): '+', '.join(sorted(missing)))
    x=frame[saved['features']].copy()
    for col in x:
        if col not in c.b.NUMERIC:x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    values={key:c.predict(model,x) for key,model in saved['models'].items()}
    scores,labels=infer_from_members(saved,values,x.AppendixDiameter.notna().to_numpy(),frame.index.to_numpy())
    actual=saved['lock']['selected'].get(procedure,procedure)
    return pd.DataFrame(dict(row_id=frame.index,score=scores[procedure],prediction=labels[procedure],
        diameter_available=x.AppendixDiameter.notna().to_numpy(),procedure=actual,score_type=saved['lock']['options'][actual]['score_type']))

def run():
    frame,x,y,config=sources();protocol=register(y,config);runner=Runner(x,y,config)
    for plan in protocol['contexts']:
        name=plan['name'];ids=np.array(plan['train']);folds=runner.search(name,ids);lock,stackers=runner.choose(name,ids,folds)
        if name=='final':_,test=external_features(config);test_ids=np.arange(len(test))
        else:test_ids=np.array(plan['test']);test=x.iloc[test_ids]
        scores,labels=runner.refit_and_predict(name,ids,test,test_ids,lock,stackers)
        if name!='final':
            table(OUT/f'{name}_metrics.csv',[dict(context=name,procedure=k,**c.metrics(y[test_ids],scores[k],labels[k])) for k in scores if k!='row_id'])
        runner.log(name+' frozen; selected='+json.dumps(lock['selected']))
        runner.preps.clear()
    count=runner.db.execute('SELECT COUNT(*) FROM fits').fetchone()[0];assert count==protocol['planned_inner_fits']
    runner.db.commit();runner.db.close()
    save(OUT/'run_status.json',dict(status='COMPLETE',inner_fits=count,contexts=6,finished_utc=c.now(),
        seconds_this_process=time.monotonic()-runner.started,external_labels_parsed_in_engine=False))

if __name__=='__main__':
    with threadpool_limits(limits=1):run()
