"""Nested pooled-data replication of a twelve-classifier ordinary-voting workflow.

No work on import. --test, --run (resumes identical registration), --ablate.
"""
from __future__ import annotations
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mpl'))
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[name]='1'
import argparse, hashlib, importlib.metadata, io, itertools, json, sqlite3, sys, time, warnings, zlib
from datetime import datetime,timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,GradientBoostingClassifier,AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB,BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import ParameterGrid,StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,matthews_corrcoef
from imblearn.under_sampling import InstanceHardnessThreshold,TomekLinks
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
import legacy_components as b

SEED=20261023
OUT=ROOT/'results'
SOURCE=ROOT.parent/'appendicitis-unification-audit'/'results'
DATA=SOURCE/'pooled_R782_D301_1081_candidate_records.csv'
CONFIG=SOURCE/'model_input_columns.json'
if not DATA.exists(): DATA=ROOT/'data'/'pooled_R782_D301_1081_candidate_records.csv'
if not CONFIG.exists(): CONFIG=ROOT/'data'/'model_input_columns.json'
FAMILIES=['LR','DT','SVM','KNN','GaussianNB','BernoulliNB','RF','GBM','AdaBoost','ExtraTrees','XGB','MLP']
BALANCES=['none','iht_tomek']
ARMS=[f'{bal}_{mode}' for bal in BALANCES for mode in ['reference','tuned']]
PRIMARY_ARM='iht_tomek_tuned'
FIT_SCHEMA='CREATE TABLE IF NOT EXISTS inner_fits(context TEXT,balance TEXT,fold INT,spec TEXT,p BLOB,pred BLOB,metrics TEXT,seconds REAL,prep_key TEXT,warnings TEXT,PRIMARY KEY(context,balance,fold,spec))'
FIT_INSERT='INSERT INTO inner_fits(context,balance,fold,spec,p,pred,metrics,seconds,prep_key,warnings) VALUES (?,?,?,?,?,?,?,?,?,?)'

def now(): return datetime.now(timezone.utc).isoformat()
def canon(v): return json.loads(json.dumps(v,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist() if hasattr(x,'tolist') else str(x)))
def text_sha(v): return hashlib.sha256(json.dumps(canon(v),sort_keys=True).encode()).hexdigest()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj): Path(p).write_text(json.dumps(canon(obj),indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def table(p,rows): pd.DataFrame(rows).to_csv(p,index=False,float_format='%.17g')
def compress_labels(p): return zlib.compress(np.asarray(p,dtype='uint8').tobytes())
def labels(blob): return np.frombuffer(zlib.decompress(blob),dtype='uint8').astype(int)

def definitions():
    refs={
      'LR':dict(C=1.,solver='lbfgs',max_iter=1000,random_state=SEED),
      'DT':dict(max_depth=None,min_samples_split=2,random_state=SEED),
      'SVM':dict(C=1.,kernel='rbf',gamma='scale',probability=True,random_state=SEED),
      'KNN':dict(n_neighbors=5,weights='uniform',n_jobs=1),
      'GaussianNB':dict(var_smoothing=1e-9),
      'BernoulliNB':dict(alpha=1.,binarize=0.),
      'RF':dict(n_estimators=100,max_depth=None,n_jobs=1,random_state=SEED),
      'GBM':dict(n_estimators=100,learning_rate=.1,random_state=SEED),
      'AdaBoost':dict(n_estimators=50,learning_rate=1.,random_state=SEED),
      'ExtraTrees':dict(n_estimators=100,max_depth=None,n_jobs=1,random_state=SEED),
      'XGB':dict(n_estimators=100,learning_rate=.3,max_depth=6,min_child_weight=1,reg_lambda=1.,
          subsample=1.,colsample_bytree=1.,n_jobs=1,random_state=SEED,objective='binary:logistic',eval_metric='logloss',tree_method='hist'),
      'MLP':dict(hidden_layer_sizes=(100,),activation='relu',solver='adam',max_iter=200,random_state=SEED)}
    grids={
      'LR':dict(C=[.01,.1,1.,10.],solver=['lbfgs','liblinear']),
      'DT':dict(max_depth=[5,10,15,20,None],min_samples_split=[2,5,10]),
      'SVM':dict(C=[.1,1.,10.],kernel=['rbf','linear'],gamma=['scale','auto']),
      'KNN':dict(n_neighbors=[3,5,7,9,11],weights=['uniform','distance']),
      'GaussianNB':{},'BernoulliNB':dict(alpha=[.1,.5,1.,2.]),
      'RF':dict(n_estimators=[100,200,300],max_depth=[10,20,None]),
      'GBM':dict(learning_rate=[.05,.1,.2],n_estimators=[100,200,300]),
      'AdaBoost':dict(learning_rate=[.5,1.],n_estimators=[100,200]),
      'ExtraTrees':dict(n_estimators=[100,200,300],max_depth=[10,20,None]),
      'XGB':dict(learning_rate=[.05,.1,.2],n_estimators=[100,200]),
      'MLP':dict(activation=['relu','tanh'],hidden_layer_sizes=[(50,),(100,)],solver=['adam'])}
    return refs,grids

def registry():
    refs,grids=definitions(); specs={}
    for family in FAMILIES:
        candidates=[('reference',refs[family])]+[('grid',{**refs[family],**params}) for params in ParameterGrid(grids[family])]
        for role,params in candidates:
            spec=dict(family=family,params=params); sid=text_sha(spec)[:20]
            if sid not in specs: specs[sid]=dict(**spec,id=sid,roles=[])
            specs[sid]['roles'].append(role)
    return list(specs.values())

def classifier(spec):
    cls=dict(LR=LogisticRegression,DT=DecisionTreeClassifier,SVM=SVC,KNN=KNeighborsClassifier,
        GaussianNB=GaussianNB,BernoulliNB=BernoulliNB,RF=RandomForestClassifier,GBM=GradientBoostingClassifier,
        AdaBoost=AdaBoostClassifier,ExtraTrees=ExtraTreesClassifier,XGB=XGBClassifier,MLP=MLPClassifier)[spec['family']]
    return cls(**spec['params'])

def metrics(y,p,pred=None):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    pred=(p>.5).astype(int) if pred is None else np.asarray(pred,dtype=int)
    assert len(y)==len(p)==len(pred) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    tp=int(np.sum((y==1)&(pred==1))); tn=int(np.sum((y==0)&(pred==0)))
    fp=int(np.sum((y==0)&(pred==1))); fn=int(np.sum((y==1)&(pred==0)))
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return dict(auroc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)),
        accuracy=(tp+tn)/len(y),balanced_accuracy=(sens+spec)/2,sensitivity=sens,specificity=spec,
        precision=tp/(tp+fp) if tp+fp else 0.,npv=tn/(tn+fn) if tn+fn else 0.,
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,mcc=float(matthews_corrcoef(y,pred)),
        brier=float(np.mean((p-y)**2)),log_loss=float(log_loss(y,p,labels=[0,1])),
        tp=tp,tn=tn,fp=fp,fn=fn,n=len(y),positive=int(y.sum()))

def vote(kind,p,pred):
    score=np.mean(p if kind=='soft' else pred,axis=1)
    return score,(score>.5).astype(int)

def prepare(x,y,ids,balance):
    ctx=b.SelectionContext(x,y,SEED)
    encoded=np.asarray(ctx.encoded,dtype=float); target=np.asarray(y,dtype=int); kept=np.asarray(ids,dtype=int)
    before=b.counts(target); steps=[]; hardness=[]
    if balance=='iht_tomek':
        majority=int(np.argmax(np.bincount(target,minlength=2)))
        # The installed sampler's actual split membership is explicit and auditable.
        hardness=[dict(train=kept[tr].tolist(),valid=kept[va].tolist())
            for tr,va in StratifiedKFold(5,shuffle=True,random_state=SEED).split(encoded,target)]
        # Pinned imblearn 0.14.0 default is RF100, same seed, one thread. An
        # explicit estimator would consume this RNG before creating CV folds.
        sampler=InstanceHardnessThreshold(estimator=None,cv=5,random_state=SEED,n_jobs=1)
        old=b.counts(target); encoded,target=sampler.fit_resample(encoded,target); kept=kept[sampler.sample_indices_]
        actual=sampler.estimator_.get_params()
        assert actual['n_estimators']==100 and actual['random_state']==SEED and actual['n_jobs']==1
        steps.append(dict(method='IHT_RF100_cv5',before=old,after=b.counts(target)))
        sampler=TomekLinks(sampling_strategy=[majority],n_jobs=1)
        old=b.counts(target); encoded,target=sampler.fit_resample(encoded,target); kept=kept[sampler.sample_indices_]
        steps.append(dict(method='Tomek_original_majority',majority_class=majority,before=old,after=b.counts(target)))
    assert len(np.unique(target))==2 and min(np.bincount(target))>11 and np.isfinite(encoded).all()
    bundle=dict(prep=ctx.prep,columns=list(x),encoder=ctx.encoder,groups=ctx.groups)
    audit=dict(training_ids=list(map(int,ids)),retained_ids=kept.tolist(),columns=list(x),balance=balance,
        before=before,after=b.counts(target),steps=steps,iht_internal_folds=hardness,
        encoded_columns=int(encoded.shape[1]),preprocessor_statistics_sha=text_sha(dict(
            medians=ctx.prep['num_imputer'].statistics_,means=ctx.prep['scaler'].mean_,scales=ctx.prep['scaler'].scale_)))
    return bundle,np.asarray(encoded),np.asarray(target,dtype=int),audit

def transform(bundle,x): return bundle['encoder'].transform(b.mixed_transform(bundle['prep'],x[bundle['columns']]))
def predict(bundle,x):
    z=transform(bundle,x); model=bundle['model']
    assert np.array_equal(model.classes_,[0,1])
    p=np.asarray(model.predict_proba(z)[:,1],dtype=float); pred=np.asarray(model.predict(z),dtype=int)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    return p,pred

def contexts(x,y,hospitals):
    strata=np.array([f'{h}|{t}' for h,t in zip(hospitals,y)])
    result=[]
    for k,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=SEED+201).split(x,strata)):
        result.append(dict(name=f'outer{k}',training_ids=tr.tolist(),test_ids=te.tolist(),purpose='mixed_nested_outer'))
    for held in ['Duesseldorf','Regensburg']:
        result.append(dict(name=f'holdout_{held}',training_ids=np.flatnonzero(hospitals!=held).tolist(),
            test_ids=np.flatnonzero(hospitals==held).tolist(),purpose='whole_hospital_holdout'))
    result.append(dict(name='final',training_ids=list(range(len(x))),test_ids=[],purpose='final_development_search'))
    return result

class Runner:
    def __init__(self,x,y,hospitals):
        self.x,self.y,self.hospitals=x,y,hospitals
        self.specs=registry(); self.byid={s['id']:s for s in self.specs}; self.cache={};self.models={}
        self.db=sqlite3.connect(OUT/'checkpoint.sqlite'); self.db.execute(FIT_SCHEMA)
        self.db.execute('CREATE TABLE IF NOT EXISTS preparations(key TEXT PRIMARY KEY,audit TEXT)')
        self.db.commit();self.processed=0;self.start=time.monotonic()
        self.planned=len(self.specs)*2*3*8

    def prepared(self,ids,balance,omit=()):
        columns=[c for c in self.x if c not in omit]
        key=text_sha(dict(training_ids=list(map(int,ids)),columns=columns,balance=balance))
        if key not in self.cache:
            bundle,a,y,audit=prepare(self.x.iloc[ids][columns],self.y[ids],ids,balance)
            self.cache[key]=(bundle,a,y,audit)
            self.db.execute('INSERT OR REPLACE INTO preparations VALUES (?,?)',(key,json.dumps(canon(audit))))
            self.db.commit()
        bundle,a,y,audit=self.cache[key]
        return dict(bundle),a,y,audit,key

    def fitted(self,ids,balance,spec,omit=()):
        key=text_sha(dict(ids=list(map(int,ids)),balance=balance,spec=spec['id'],omit=list(omit)))
        if key not in self.models:
            bundle,a,y,audit,prep_key=self.prepared(ids,balance,omit)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always'); model=classifier(spec).fit(a,y)
            bundle.update(model=model,spec=spec,balance=balance,training_ids=list(map(int,ids)),prep_key=prep_key,
                fit_warnings=[dict(category=w.category.__name__,message=str(w.message)) for w in caught])
            self.models[key]=bundle
        return self.models[key]

    def progress(self,context):
        elapsed=time.monotonic()-self.start
        state=dict(status='RUNNING',context=context,inner_fits_processed=self.processed,planned_inner_fits=self.planned,
            elapsed_this_process=elapsed,updated_utc=now())
        save(OUT/'run_status.json',state)
        print(f'{now()} {context}: {self.processed}/{self.planned} inner fits; {elapsed/60:.1f} min this process',flush=True)

    def search(self,context,ids):
        self.cache.clear();self.models.clear()
        strata=np.array([f'{self.hospitals[i]}|{self.y[i]}' for i in ids])
        folds=list(StratifiedKFold(3,shuffle=True,random_state=SEED+11).split(ids,strata))
        split_record=dict(context=context,training_ids=ids.tolist(),folds=[dict(fold=k,training_ids=ids[tr].tolist(),validation_ids=ids[va].tolist()) for k,(tr,va) in enumerate(folds)])
        save(OUT/f'{context}_inner_splits.json',split_record)
        oof={}; rankings={}; base_rows=[]
        for balance in BALANCES:
            for spec in self.specs:
                p=np.full(len(ids),np.nan); pred=np.zeros(len(ids),dtype=int); fold_metrics=[]
                for k,(tr,va) in enumerate(folds):
                    row=self.db.execute('SELECT p,pred,metrics FROM inner_fits WHERE context=? AND balance=? AND fold=? AND spec=?',(context,balance,k,spec['id'])).fetchone()
                    if row is None:
                        start=time.monotonic(); bundle,a,y,audit,prep_key=self.prepared(ids[tr],balance)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter('always'); bundle['model']=classifier(spec).fit(a,y)
                            q,label=predict(bundle,self.x.iloc[ids[va]])
                        met=metrics(self.y[ids[va]],q,label)
                        ws=[dict(category=w.category.__name__,message=str(w.message)) for w in caught]
                        self.db.execute(FIT_INSERT,(context,balance,k,spec['id'],b.compress_p(q),compress_labels(label),
                            json.dumps(met),time.monotonic()-start,prep_key,json.dumps(ws)))
                        self.db.commit(); row=(b.compress_p(q),compress_labels(label),json.dumps(met))
                    p[va]=b.decompress_p(row[0]);pred[va]=labels(row[1]);fold_metrics.append(json.loads(row[2]))
                    self.processed+=1
                    if self.processed%30==0:self.progress(context)
                oof[(balance,spec['id'])]=(p,pred)
                result=dict(spec_id=spec['id'],family=spec['family'],balance=balance,params=spec['params'],roles=spec['roles'],
                    mean_accuracy=float(np.mean([m['accuracy'] for m in fold_metrics])),
                    mean_auc=float(np.mean([m['auroc'] for m in fold_metrics])),
                    mean_brier=float(np.mean([m['brier'] for m in fold_metrics])))
                rankings[(balance,spec['id'])]=result;base_rows.append(result)
        table(OUT/f'{context}_base_search.csv',base_rows)
        def base_order(balance,spec):
            r=rankings[(balance,spec['id'])];return -r['mean_accuracy'],-r['mean_auc'],r['mean_brier'],spec['id']
        options={};arms={}; inner_p={};inner_labels={}
        for balance,mode in itertools.product(BALANCES,['reference','tuned']):
            arm=f'{balance}_{mode}'; chosen={}
            for family in FAMILIES:
                candidates=[s for s in self.specs if s['family']==family and (mode=='tuned' or 'reference' in s['roles'])]
                chosen[family]=min(candidates,key=lambda s:base_order(balance,s))['id']
            top=sorted(FAMILIES,key=lambda f:base_order(balance,self.byid[chosen[f]]))[:5]
            arms[arm]=dict(balance=balance,mode=mode,chosen=chosen,top5_families=top,
                top5_spec_ids=[chosen[f] for f in top])
            for family in FAMILIES:
                name=f'{arm}__single_{family}';sid=chosen[family]
                p,pred=oof[(balance,sid)]
                options[name]=self.option(name,arm,'single',[sid],[family],p,pred,folds,ids)
                inner_p[name]=p;inner_labels[name]=pred
            for count in range(2,6):
                for ranks in itertools.combinations(range(5),count):
                    members=[chosen[top[i]] for i in ranks]
                    p=np.column_stack([oof[(balance,sid)][0] for sid in members])
                    pred=np.column_stack([oof[(balance,sid)][1] for sid in members])
                    for kind in ['hard','soft']:
                        name=f'{arm}__{kind}_{"".join(str(i+1) for i in ranks)}'
                        q,label=vote(kind,p,pred)
                        options[name]=self.option(name,arm,kind,members,[top[i] for i in ranks],q,label,folds,ids)
                        inner_p[name]=q;inner_labels[name]=label
        def ordering(name):
            r=options[name]
            return -r['mean_accuracy'],-r['mean_auc'],r['mean_brier'],len(r['members']),0 if r['kind']=='soft' else 1,name
        selected={arm:min([n for n,v in options.items() if v['arm']==arm and v['kind']!='single'],key=ordering) for arm in ARMS}
        lock=dict(context=context,training_ids=ids.tolist(),arms=arms,options=options,arm_selected=selected,
            primary=selected[PRIMARY_ARM],overall=min(options,key=ordering),registered_source_sha=sha(__file__),locked_utc=now())
        assert len(options)==256
        save(OUT/f'{context}_selection_lock.json',lock)
        table(OUT/f'{context}_inner_scores.csv',dict(row_id=ids,**inner_p))
        table(OUT/f'{context}_inner_labels.csv',dict(row_id=ids,**inner_labels))
        table(OUT/f'{context}_base_oof_scores.csv',dict(row_id=ids,**{f'{bal}__{sid}':v[0] for (bal,sid),v in oof.items()}))
        table(OUT/f'{context}_base_oof_labels.csv',dict(row_id=ids,**{f'{bal}__{sid}':v[1] for (bal,sid),v in oof.items()}))
        return lock

    def option(self,name,arm,kind,members,families,p,pred,folds,ids):
        results=[metrics(self.y[ids[va]],p[va],pred[va]) for _,va in folds]
        return dict(name=name,arm=arm,kind=kind,members=members,families=families,
            mean_accuracy=float(np.mean([r['accuracy'] for r in results])),mean_auc=float(np.mean([r['auroc'] for r in results])),
            mean_brier=float(np.mean([r['brier'] for r in results])),
            score_type='positive_vote_fraction' if kind=='hard' else 'probability')

    def evaluate(self,context,ids,test_ids):
        lock=self.search(context,ids)
        all_members=sorted({(lock['arms'][v['arm']]['balance'],sid) for v in lock['options'].values() for sid in v['members']})
        fitted={f'{bal}__{sid}':self.fitted(ids,bal,self.byid[sid]) for bal,sid in all_members}
        joblib.dump(dict(lock=lock,models=fitted,features=list(self.x)),OUT/f'{context}_models.joblib',compress=3)
        # Final all-data predictions are only an explicitly named inference check.
        target_ids=np.arange(len(self.x)) if context=='final' else np.asarray(test_ids,dtype=int)
        members={key:predict(model,self.x.iloc[target_ids]) for key,model in fitted.items()}
        scores={};predictions={}
        for name,option in lock['options'].items():
            balance=lock['arms'][option['arm']]['balance']
            p=np.column_stack([members[f'{balance}__{sid}'][0] for sid in option['members']])
            pred=np.column_stack([members[f'{balance}__{sid}'][1] for sid in option['members']])
            q,label=(p[:,0],pred[:,0]) if option['kind']=='single' else vote(option['kind'],p,pred)
            scores[name]=q;predictions[name]=label
        alias={f'ARM_SELECTED_{arm}':name for arm,name in lock['arm_selected'].items()}
        alias.update(PRIMARY_PAPER=lock['primary'],OVERALL_SELECTED=lock['overall'])
        for name,actual in alias.items():scores[name]=scores[actual];predictions[name]=predictions[actual]
        stem=f'{context}_in_sample' if context=='final' else f'{context}_test'
        table(OUT/f'{stem}_scores_frozen.csv',dict(row_id=target_ids,**scores))
        table(OUT/f'{stem}_labels_frozen.csv',dict(row_id=target_ids,**predictions))
        table(OUT/f'{stem}_member_scores.csv',dict(row_id=target_ids,**{k:v[0] for k,v in members.items()}))
        table(OUT/f'{stem}_member_labels.csv',dict(row_id=target_ids,**{k:v[1] for k,v in members.items()}))
        save(OUT/f'{context}_freeze.json',dict(context=context,created_utc=now(),
            lock_sha=sha(OUT/f'{context}_selection_lock.json'),scores_sha=sha(OUT/f'{stem}_scores_frozen.csv'),
            labels_sha=sha(OUT/f'{stem}_labels_frozen.csv'),models_sha=sha(OUT/f'{context}_models.joblib'),
            is_independent_test=context!='final'))
        if context!='final':
            results=[]
            for name,p in scores.items():
                actual=alias.get(name,name);option=lock['options'][actual]
                results.append(dict(context=context,procedure=name,actual_option=actual,score_type=option['score_type'],
                    **metrics(self.y[target_ids],p,predictions[name])))
            table(OUT/f'{context}_metrics.csv',results)
        print(f'{now()} {context} frozen; primary={lock["primary"]}; overall={lock["overall"]}',flush=True)
        return lock

def load_data():
    frame=pd.read_csv(DATA); config=read(CONFIG); features=config['features']
    assert len(frame)==1081 and len(features)==34 and frame.record_key.is_unique
    x=frame[features].copy();y=frame[config['target']].to_numpy(dtype=int);h=frame.source_hospital.to_numpy(dtype=str)
    assert int(y.sum())==693 and set(h)=={'Regensburg','Duesseldorf'}
    for c in x:
        if c not in b.NUMERIC:x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    assert not set(features)&set(config['metadata_exclude_from_model'])
    return frame,x,y,h

def register(x,y,h):
    OUT.mkdir(parents=True,exist_ok=True)
    versions={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','scikit-learn','imbalanced-learn','xgboost','joblib','threadpoolctl']}
    items=registry();plans=contexts(x,y,h)
    protocol=canon(dict(version='pooled-voting-v1',client_date='2026-10-23',seed=SEED,
        engine_sha=sha(__file__),helper_sha=sha(ROOT/'legacy_components.py'),protocol_sha=sha(ROOT/'protocol.md'),
        data_sha=sha(DATA),feature_config_sha=sha(CONFIG),python=sys.version,packages=versions,
        registry=items,contexts=plans,planned_inner_fits=len(items)*2*3*len(plans),outer_folds=5,inner_folds=3,
        arms=ARMS,primary_arm=PRIMARY_ARM,primary='best training-selected voting mode/subset of top five tuned IHT-Tomek families',
        features=list(x),target_positive=int(y.sum()),limits=['Exploratory reused cohorts.','Pooled CV is internal, not previous external validation.',
            'Reference-label dependence through scores/diameter remains.','Final full-data search scores are not test performance.']))
    path=OUT/'registration.json'
    if path.exists(): assert read(path)['protocol']==protocol,'Data, code, settings or software changed; use a new results directory.'
    else:save(path,dict(registered_utc=now(),protocol=protocol))
    save(OUT/'registry.json',items);save(OUT/'context_plan.json',plans)
    save(OUT/'environment.json',dict(python=sys.version,packages=versions))
    return plans

def synthetic_tests():
    rng=np.random.default_rng(SEED);n=90
    x=pd.DataFrame({c:rng.normal(size=n) if c in b.NUMERIC else rng.choice(['yes','no'],n).astype(object)
        for c in read(CONFIG)['features']})
    x.loc[::4,'CRPEntry']=np.nan;x.loc[::5,'Sex']=np.nan
    y=np.r_[np.zeros(35,dtype=int),np.ones(55,dtype=int)]
    checks=[]
    for balance in BALANCES:
        bundle,a,target,audit=prepare(x.iloc[:75],y[:75],np.arange(75),balance)
        assert set(audit['retained_ids']).issubset(range(75))
        for fold in audit['iht_internal_folds']:assert set(fold['train']).isdisjoint(fold['valid']) and set(fold['train']+fold['valid']).issubset(range(75))
        snapshot=text_sha(bundle['prep']['num_imputer'].statistics_)
        unseen=x.iloc[75:].copy();unseen['Age']=100000;unseen['Sex']='unseen_category'
        for family in FAMILIES:
            spec=next(s for s in registry() if s['family']==family and 'reference' in s['roles'])
            with warnings.catch_warnings():
                warnings.simplefilter('ignore');bundle['model']=classifier(spec).fit(a,target);p,pred=predict(bundle,unseen)
            assert len(p)==15 and set(pred).issubset({0,1})
            payload=io.BytesIO();joblib.dump(bundle,payload);payload.seek(0)
            q,qlabel=predict(joblib.load(payload),unseen)
            assert np.array_equal(p,q) and np.array_equal(pred,qlabel)
            checks.append(f'{balance}/{family}')
        assert snapshot==text_sha(bundle['prep']['num_imputer'].statistics_)
    p=np.array([[.99,.01],[.8,.7]]);pred=np.array([[1,0],[0,0]])
    hs,hl=vote('hard',p,pred);ss,sl=vote('soft',p,pred)
    assert hl.tolist()==[0,0] and sl.tolist()==[0,1] and hs.tolist()==[.5,0.]
    db=sqlite3.connect(':memory:');db.execute(FIT_SCHEMA)
    db.execute(FIT_INSERT,('test','none',0,'spec',b.compress_p(ss),compress_labels(sl),'{}',.1,'prep','[]'))
    record=db.execute('SELECT p,pred FROM inner_fits').fetchone()
    assert np.array_equal(b.decompress_p(record[0]),ss) and np.array_equal(labels(record[1]),sl);db.close()
    return dict(status='PASS',reference_classifier_roundtrips=checks,
        checks=['training-only transforms','unseen categories','IHT membership','all twelve classifiers',
            'hard/soft vote distinction and negative tie rule','SQLite checkpoint roundtrip'])

def run():
    frame,x,y,h=load_data();plans=register(x,y,h);runner=Runner(x,y,h)
    start=time.monotonic();last=''
    for plan in plans:
        last=plan['name'];runner.evaluate(last,np.array(plan['training_ids']),np.array(plan['test_ids']))
    count=runner.db.execute('SELECT count(*) FROM inner_fits').fetchone()[0]
    assert count==runner.planned
    runner.db.close()
    save(OUT/'run_status.json',dict(status='CORE_COMPLETE',inner_fits=count,contexts=len(plans),
        seconds_this_process=time.monotonic()-start,finished_utc=now(),feature_ablation_status='PENDING'))
    print(f'CORE_COMPLETE {count} inner fits, {(time.monotonic()-start)/60:.1f} minutes this process',flush=True)

def ablate():
    frame,x,y,h=load_data();register(x,y,h);runner=Runner(x,y,h)
    variants=[([c],f'omit_{c}') for c in x]+[(['AlvaradoScore','PediatricAppendicitisScore','AppendixDiameter'],'omit_three_direct_label_inputs')]
    all_results=[]
    for k in range(5):
        context=f'outer{k}';lock=read(OUT/f'{context}_selection_lock.json');option=lock['options'][lock['primary']]
        plan=next(p for p in contexts(x,y,h) if p['name']==context);ids=np.array(plan['training_ids']);test=np.array(plan['test_ids'])
        for omit,name in variants:
            path=OUT/f'ablation_{context}_{name}.csv'
            if not path.exists():
                runner.cache.clear();runner.models.clear();members=[runner.fitted(ids,'iht_tomek',runner.byid[i],omit) for i in option['members']]
                predictions=[predict(m,x.iloc[test]) for m in members]
                p,pred=vote(option['kind'],np.column_stack([r[0] for r in predictions]),np.column_stack([r[1] for r in predictions]))
                table(path,dict(row_id=test,score=p,prediction=pred))
                save(OUT/f'ablation_{context}_{name}_audit.json',dict(context=context,omitted=omit,training_ids=ids.tolist(),test_ids=test.tolist(),
                    kind=option['kind'],member_ids=option['members'],prep_keys=[m['prep_key'] for m in members],
                    primary_selection_lock_sha=sha(OUT/f'{context}_selection_lock.json'),prediction_sha=sha(path),
                    warnings=[m['fit_warnings'] for m in members],retuned=False,reselected=False))
            p=pd.read_csv(path,float_precision='round_trip');all_results.append(dict(context=context,variant=name,
                **metrics(y[p.row_id.to_numpy()],p.score.to_numpy(),p.prediction.to_numpy())))
        print(f'{now()} {context}: all {len(variants)} fixed-configuration feature ablations complete',flush=True)
    table(OUT/'ablation_fold_metrics.csv',all_results);runner.db.close()
    status=read(OUT/'run_status.json');status.update(status='COMPLETE',feature_ablation_status='COMPLETE',
        feature_ablation_variants=len(variants),feature_ablation_outer_evaluations=len(all_results),ablation_finished_utc=now())
    save(OUT/'run_status.json',status)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--ablate',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.test:OUT.mkdir(parents=True,exist_ok=True);result=synthetic_tests();save(OUT/'synthetic_tests.json',result);print(json.dumps(result))
        if args.run:run()
        if args.ablate:ablate()
