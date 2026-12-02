"""Broad appendicitis method screen; imported by the one-cell Kaggle launcher.

Fixed method settings, not every algorithm/hyperparameter ever proposed.
5-fold CV on 344 patients chooses the winner; 86 holdout patients evaluate it.
Then refit that configuration on 430 and evaluate 301 external patients once.
The earlier pilot already examined Düsseldorf; this is follow-up validation.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import csv
import gzip
import hashlib
import inspect
import itertools
import json
import shutil
import sqlite3
import sys
import time
import threading
import traceback
import urllib.request
import warnings
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.calibration import calibration_curve
from sklearn.cluster import MiniBatchKMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.feature_selection import chi2, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
    log_loss, matthews_corrcoef, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.ensemble import (BalancedBaggingClassifier, BalancedRandomForestClassifier,
    EasyEnsembleClassifier, RUSBoostClassifier)
from imblearn.over_sampling import (ADASYN, BorderlineSMOTE, KMeansSMOTE, RandomOverSampler,
    SMOTE, SMOTEN, SMOTENC, SVMSMOTE)
from imblearn.under_sampling import (AllKNN, ClusterCentroids, CondensedNearestNeighbour,
    EditedNearestNeighbours, InstanceHardnessThreshold, NearMiss, NeighbourhoodCleaningRule,
    OneSidedSelection, RandomUnderSampler, RepeatedEditedNearestNeighbours, TomekLinks)
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

VERSION = "2026-10-21-v1"
WARNING_CONTEXT = threading.local()
SEED = 20261021
TARGET = "DiagnosisByCriteria"
DEMOGRAPHIC = ["Age", "BMI", "Sex", "Height", "Weight"]
SYMPTOMS = ["MigratoryPain", "LowerAbdominalPainRight", "ReboundTenderness", "CoughingPain",
    "PsoasSign", "Nausea", "AppetiteLoss", "BodyTemp", "Dysuria", "Stool", "Peritonitis"]
LABS = ["WBCCount", "NeutrophilPerc", "KetonesInUrine", "ErythrocytesInUrine", "WBCInUrine", "CRPEntry"]
SCORES = ["AlvaradoScore", "PediatricAppendicitisScore"]
US = ["AppendixOnSono", "AppendixDiameter", "FreeFluids", "AppendixWallLayers", "Kokarde",
    "SurroundingTissueReaction", "PathLymphNodes", "MesentricLymphadenitis", "BowelWallThick",
    "Ileus", "FecalImpaction", "Meteorism", "Enteritis"]
FEATURES = DEMOGRAPHIC + SCORES + SYMPTOMS + LABS + US
NUMERIC = ["Age", "BMI", "Height", "Weight", "AlvaradoScore", "PediatricAppendicitisScore",
    "AppendixDiameter", "BodyTemp", "WBCCount", "NeutrophilPerc", "CRPEntry"]
CLINICAL = DEMOGRAPHIC + SYMPTOMS + LABS
FS_METHODS = ["none_37", "manual_clinical_22", "manual_label_inputs_removed_34", "variance",
    "correlation_095", "mi_8", "mi_15", "mi_22", "anova_8", "anova_15", "anova_22",
    "chi2_10", "chi2_20", "rf_importance_10", "rf_importance_20", "extra_importance_10",
    "extra_importance_20", "l1_nonzero", "elasticnet_nonzero", "rfe_rf_10", "rfe_rf_20",
    "rfe_lr_10", "rfe_lr_20", "sfs_lr_5", "sfs_lr_10", "grouped_rfecv_8_15_22",
    "cv_rf_permutation_15", "hybrid_mi_corr_15", "hybrid_mi30_rfe_rf15"]
BALANCERS = ["none", "class_weight", "random_over", "random_under", "smotenc",
    "smotenc_tomek", "smotenc_enn", "smoten_categorical_only", "smote_encoded",
    "borderline1_encoded", "borderline2_encoded", "svmsmote_encoded", "adasyn_encoded",
    "kmeans_smote_encoded", "smote_tomek_encoded", "smote_enn_encoded", "tomek", "enn",
    "renn", "allknn", "nearmiss1", "nearmiss2", "nearmiss3", "iht", "one_sided",
    "neighbourhood_cleaning", "condensed_nn", "cluster_centroids_encoded", "iht_tomek",
    "random_over_tomek"]
MODELS = ["LR", "RF", "ExtraTrees", "GBM", "XGBoost", "SVM_RBF", "KNN", "GaussianNB",
    "DecisionTree", "AdaBoost", "HistGBM", "MLP", "BalancedRF", "EasyEnsemble", "RUSBoost",
    "BalancedBagging", "SoftVote"]
INTERNAL_BALANCED = {"BalancedRF", "EasyEnsemble", "RUSBoost", "BalancedBagging"}
VOTE_MEMBERS = ["LR", "RF", "GBM", "XGBoost"]
HASHES = {
    "appendicitis-development.csv":"b792d08bcc2f30a8e0cbdb4e9a10d279d521afd4e369de681de656a0bec64d70",
    "appendicitis-external.csv":"b149465ad13248d30d5b2314649dd4e6bd36369445ff7594f505adbd1c5da8b4"}
URLS = {"appendicitis-development.csv":"https://raw.githubusercontent.com/i6092467/pediatric-appendicitis-ml-ext/main/data/app_data.csv",
    "appendicitis-external.csv":"https://raw.githubusercontent.com/i6092467/pediatric-appendicitis-ml-ext/main/data/app_data_ext.csv"}


class Incompatible(Exception):
    pass


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_text(obj):
    return json.dumps(obj, ensure_ascii=False, default=lambda x: x.item() if isinstance(x,np.generic)
                      else x.tolist() if isinstance(x,np.ndarray) else str(x), allow_nan=False)


def save_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json_text(obj), encoding="utf-8")
    temp.replace(path)


def counts(y):
    return {str(k):int(v) for k,v in sorted(Counter(np.asarray(y).astype(int)).items())}


def corrections(x):
    x = x.copy()
    t, w = x.BodyTemp < 30, x.WBCCount > 1000
    audit = {"temperature_26_9_to_36_9":int(t.sum()), "wbc_divide_1000":int(w.sum())}
    x.loc[t,"BodyTemp"] = 36.9
    x.loc[w,"WBCCount"] = x.loc[w,"WBCCount"] / 1000
    for c in x:
        if c not in NUMERIC:
            x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    return x, audit


def fit_preprocessor(x):
    """Independent per-source-column transforms; dictionary contains standard objects only."""
    cols = list(x.columns)
    nums, cats = [c for c in cols if c in NUMERIC], [c for c in cols if c not in NUMERIC]
    p = {"columns":cols, "nums":nums, "cats":cats}
    if nums:
        p["num_imputer"] = SimpleImputer(strategy="median", keep_empty_features=True).fit(x[nums])
        p["scaler"] = StandardScaler().fit(p["num_imputer"].transform(x[nums]))
    if cats:
        p["cat_imputer"] = SimpleImputer(strategy="most_frequent", keep_empty_features=True).fit(x[cats])
        p["ordinal"] = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(
            p["cat_imputer"].transform(x[cats]))
    return p


def mixed_transform(p, x):
    cols, nums, cats = p["columns"], p["nums"], p["cats"]
    values = np.zeros((len(x),len(cols)), dtype=float)
    if nums:
        values[:,[cols.index(c) for c in nums]] = p["scaler"].transform(p["num_imputer"].transform(x[nums]))
    if cats:
        values[:,[cols.index(c) for c in cats]] = p["ordinal"].transform(p["cat_imputer"].transform(x[cats]))
    return np.column_stack([values,x[cols].isna().to_numpy(dtype=float)])


def subset_mixed(m, all_cols, selected):
    idx = [all_cols.index(c) for c in selected]
    return m[:,idx + [len(all_cols)+i for i in idx]]


def fit_encoder(m, cols):
    entries = []
    for i,c in enumerate(cols):
        transform = "passthrough" if c in NUMERIC else OneHotEncoder(handle_unknown="ignore",sparse_output=False)
        entries += [(f"v{i}",transform,[i]),(f"m{i}","passthrough",[len(cols)+i])]
    e = ColumnTransformer(entries, sparse_threshold=0).fit(m)
    groups = []
    for i in range(len(cols)):
        groups.append(np.r_[np.arange(e.output_indices_[f"v{i}"].start,e.output_indices_[f"v{i}"].stop),
                            np.arange(e.output_indices_[f"m{i}"].start,e.output_indices_[f"m{i}"].stop)])
    return e, groups


def select_top(scores, k):
    scores = np.nan_to_num(np.asarray(scores,dtype=float),nan=0.,posinf=1e12,neginf=-1e12)
    return sorted(np.argsort(-scores,kind="stable")[:min(k,len(scores))].tolist())


class SelectionContext:
    def __init__(self,x,y,seed):
        self.x, self.y, self.seed = x, np.asarray(y,dtype=int), int(seed)
        self.cols = list(x.columns)
        self.prep = fit_preprocessor(x)
        self.mixed = mixed_transform(self.prep,x)
        self.encoder,self.groups = fit_encoder(self.mixed,self.cols)
        self.encoded = self.encoder.transform(self.mixed)
        self.cache, self.details = {}, {}

    def group_scores(self, vector, selected=None):
        chosen = list(range(len(self.cols))) if selected is None else selected
        result, offset = [],0
        for i in chosen:
            width = len(self.groups[i])
            if selected is None:
                result.append(float(np.sum(np.abs(vector[self.groups[i]]))))
            else:
                result.append(float(np.sum(np.abs(vector[offset:offset+width]))))
            offset += width
        return np.asarray(result)

    def scores(self, method):
        key = "scores:"+method
        if key in self.cache:
            return self.cache[key]
        if method == "mi":
            d = [i for i,c in enumerate(self.cols) if c not in NUMERIC] + list(range(len(self.cols),2*len(self.cols)))
            v = mutual_info_classif(self.mixed,self.y,discrete_features=d,random_state=self.seed,n_neighbors=3)
            s = v[:len(self.cols)] + v[len(self.cols):]
        elif method == "anova":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                v = np.nan_to_num(f_classif(self.encoded,self.y)[0],nan=0.,posinf=1e12)
            s = np.array([np.max(v[g]) for g in self.groups])
        elif method == "chi2":
            s = []
            for i,c in enumerate(self.cols):
                a = self.mixed[:,i]
                if c in NUMERIC:
                    a = np.digitize(a,np.unique(np.quantile(a,[.25,.5,.75])))
                d = OneHotEncoder(sparse_output=False).fit_transform(np.column_stack([a,self.mixed[:,len(self.cols)+i]]))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v = chi2(d,self.y)[0]
                s.append(float(np.nan_to_num(v,nan=0.).max()))
            s = np.asarray(s)
        else:
            if method == "rf":
                model = RandomForestClassifier(n_estimators=100,min_samples_leaf=2,n_jobs=1,random_state=self.seed)
            elif method == "extra":
                model = ExtraTreesClassifier(n_estimators=100,min_samples_leaf=2,n_jobs=1,random_state=self.seed)
            elif method == "l1":
                model = LogisticRegression(penalty="l1",solver="liblinear",C=.2,max_iter=2000,random_state=self.seed)
            elif method == "elasticnet":
                model = LogisticRegression(penalty="elasticnet",solver="saga",l1_ratio=.5,C=.3,
                                           max_iter=2000,tol=1e-3,random_state=self.seed)
            else:
                raise ValueError(method)
            model.fit(self.encoded,self.y)
            v = model.feature_importances_ if hasattr(model,"feature_importances_") else model.coef_[0]
            s = self.group_scores(v)
        self.cache[key] = np.nan_to_num(s,nan=0.,posinf=1e12)
        return self.cache[key]

    def redundancy(self):
        if "redundancy" not in self.cache:
            with np.errstate(invalid="ignore",divide="ignore"):
                corr = np.nan_to_num(np.corrcoef(self.encoded,rowvar=False),nan=0.)
            self.cache["redundancy"] = np.array([[np.max(np.abs(corr[np.ix_(a,b)]))
                                               for b in self.groups] for a in self.groups])
        return self.cache["redundancy"]

    def rfe(self, family, k, start=None):
        chosen = list(range(len(self.cols))) if start is None else list(start)
        trace = []
        while len(chosen)>k:
            ids = np.concatenate([self.groups[i] for i in chosen])
            model = (RandomForestClassifier(n_estimators=80,min_samples_leaf=2,n_jobs=1,random_state=self.seed)
                     if family=="rf" else LogisticRegression(C=1,max_iter=1500,random_state=self.seed))
            model.fit(self.encoded[:,ids],self.y)
            v = model.feature_importances_ if hasattr(model,"feature_importances_") else model.coef_[0]
            scores = self.group_scores(v,chosen)
            drop_n = min(len(chosen)-k,max(1,int(np.ceil(len(chosen)*.25))))
            drop = set(np.argsort(scores,kind="stable")[:drop_n])
            trace.append({"remaining":len(chosen),"dropped":[self.cols[chosen[i]] for i in sorted(drop)]})
            chosen = [v for i,v in enumerate(chosen) if i not in drop]
        return sorted(chosen),trace

    def subset_cv_auc(self, chosen):
        key = ("subset_auc",tuple(sorted(chosen)))
        if key in self.cache:
            return self.cache[key]
        cols = [self.cols[i] for i in chosen]
        values = []
        for tr,va in StratifiedKFold(3,shuffle=True,random_state=self.seed+73).split(self.x,self.y):
            xp = self.x.iloc[tr][cols]
            prep = fit_preprocessor(xp)
            m = mixed_transform(prep,xp)
            enc,_ = fit_encoder(m,cols)
            model = LogisticRegression(C=1,max_iter=1000,random_state=self.seed)
            model.fit(enc.transform(m),self.y[tr])
            p = model.predict_proba(enc.transform(mixed_transform(prep,self.x.iloc[va][cols])))[:,1]
            values.append(roc_auc_score(self.y[va],p))
        self.cache[key] = float(np.mean(values))
        return self.cache[key]

    def forward_path(self,k):
        path = self.cache.setdefault("forward_path",[])
        while len(path)<min(k,len(self.cols)):
            choices = [(self.subset_cv_auc(path+[i]),i) for i in range(len(self.cols)) if i not in path]
            best = max(choices,key=lambda t:(t[0],-t[1]))[1]
            path.append(best)
        return sorted(path[:k])

    def cv_permutation(self):
        scores = np.zeros(len(self.cols))
        for fold,(tr,va) in enumerate(StratifiedKFold(3,shuffle=True,random_state=self.seed+91).split(self.x,self.y)):
            prep = fit_preprocessor(self.x.iloc[tr])
            mt = mixed_transform(prep,self.x.iloc[tr])
            enc,groups = fit_encoder(mt,self.cols)
            model = RandomForestClassifier(n_estimators=80,min_samples_leaf=2,n_jobs=1,random_state=self.seed)
            model.fit(enc.transform(mt),self.y[tr])
            v = enc.transform(mixed_transform(prep,self.x.iloc[va]))
            base = roc_auc_score(self.y[va],model.predict_proba(v)[:,1])
            rng = np.random.default_rng(self.seed+fold)
            for i,g in enumerate(groups):
                losses=[]
                for _ in range(3):
                    z=v.copy(); z[:,g]=v[rng.permutation(len(v))][:,g]
                    losses.append(base-roc_auc_score(self.y[va],model.predict_proba(z)[:,1]))
                scores[i] += np.mean(losses)/3
        return scores

    def select(self,name):
        if name in self.details:
            return self.details[name]["selected"],self.details[name]
        t = time.monotonic(); extra={}; scores=None
        if name=="none_37":
            ids=list(range(len(self.cols)))
        elif name=="manual_clinical_22":
            ids=[i for i,c in enumerate(self.cols) if c in CLINICAL]
        elif name=="manual_label_inputs_removed_34":
            ids=[i for i,c in enumerate(self.cols) if c not in SCORES+["AppendixDiameter"]]
        elif name=="variance":
            ids=[i for i in range(len(self.cols)) if np.var(self.mixed[:,i])>1e-12 or np.var(self.mixed[:,len(self.cols)+i])>1e-12]
        elif name=="correlation_095":
            r=self.redundancy(); ids=[]
            for i in range(len(self.cols)):
                if not ids or np.max(r[i,ids])<=.95:
                    ids.append(i)
        elif name.startswith(("mi_","anova_","chi2_")):
            family,k=name.rsplit("_",1); scores=self.scores(family); ids=select_top(scores,int(k))
        elif name.startswith(("rf_importance_","extra_importance_")):
            family=name.split("_")[0]; scores=self.scores(family); ids=select_top(scores,int(name.rsplit("_",1)[1]))
        elif name in ("l1_nonzero","elasticnet_nonzero"):
            scores=self.scores(name.split("_")[0]); ids=np.flatnonzero(scores>1e-6).tolist()
        elif name.startswith("rfe_"):
            _,family,k=name.split("_"); ids,extra["elimination_trace"]=self.rfe(family,int(k))
        elif name.startswith("sfs_lr_"):
            ids=self.forward_path(int(name.rsplit("_",1)[1])); extra["forward_path"]=[self.cols[i] for i in self.cache["forward_path"]]
        elif name=="grouped_rfecv_8_15_22":
            means={}
            for k in [8,15,22]:
                aucs=[]
                for tr,va in StratifiedKFold(3,shuffle=True,random_state=self.seed+39).split(self.x,self.y):
                    ctx=SelectionContext(self.x.iloc[tr],self.y[tr],self.seed+39)
                    idx,_=ctx.rfe("rf",k)
                    chosen=[ctx.cols[i] for i in idx]
                    prep=fit_preprocessor(self.x.iloc[tr][chosen]); m=mixed_transform(prep,self.x.iloc[tr][chosen])
                    enc,_=fit_encoder(m,chosen)
                    clf=RandomForestClassifier(n_estimators=80,min_samples_leaf=2,n_jobs=1,random_state=self.seed)
                    clf.fit(enc.transform(m),self.y[tr])
                    p=clf.predict_proba(enc.transform(mixed_transform(prep,self.x.iloc[va][chosen])))[:,1]
                    aucs.append(roc_auc_score(self.y[va],p))
                means[k]=float(np.mean(aucs))
            best=max(means,key=lambda k:(means[k],-k)); ids,trace=self.rfe("rf",best)
            extra={"three_fold_budget_auroc":means,"selected_budget":best,"elimination_trace":trace}
        elif name=="cv_rf_permutation_15":
            scores=self.cv_permutation(); ids=select_top(scores,15)
        elif name=="hybrid_mi_corr_15":
            scores=self.scores("mi"); norm=scores/max(float(scores.max()),1e-12); r=self.redundancy(); ids=[]
            while len(ids)<min(15,len(self.cols)):
                remaining=[i for i in range(len(self.cols)) if i not in ids]
                best=max(remaining,key=lambda i:(norm[i]-(.5*np.mean(r[i,ids]) if ids else 0),-i))
                ids.append(best)
            ids=sorted(ids)
        elif name=="hybrid_mi30_rfe_rf15":
            scores=self.scores("mi"); start=select_top(scores,30)
            ids,extra["elimination_trace"]=self.rfe("rf",15,start)
        else:
            raise ValueError(name)
        if not ids:
            raise Incompatible("Feature selector returned zero source features; no silent replacement selection.")
        chosen=[self.cols[i] for i in sorted(ids)]
        detail={"method":name,"selected":chosen,"n_features":len(chosen),"seconds":time.monotonic()-t,
                "seed":self.seed,**extra}
        if scores is not None:
            detail["scores_by_source_feature"]={c:float(v) for c,v in zip(self.cols,scores)}
        self.details[name]=detail
        return chosen,detail


def make_model(name,seed=SEED):
    args={"random_state":int(seed)}
    factories={
        "LR":lambda:LogisticRegression(C=1,max_iter=2000,**args),
        "RF":lambda:RandomForestClassifier(n_estimators=150,min_samples_leaf=2,n_jobs=1,**args),
        "ExtraTrees":lambda:ExtraTreesClassifier(n_estimators=150,min_samples_leaf=2,n_jobs=1,**args),
        "GBM":lambda:GradientBoostingClassifier(n_estimators=100,max_depth=2,learning_rate=.05,**args),
        "XGBoost":lambda:XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=3,
            subsample=.8,colsample_bytree=.8,reg_lambda=5,n_jobs=1,eval_metric="logloss",tree_method="hist",**args),
        "SVM_RBF":lambda:SVC(C=1,kernel="rbf",probability=True,max_iter=10000,**args),
        "KNN":lambda:KNeighborsClassifier(n_neighbors=7,weights="distance",n_jobs=1),
        "GaussianNB":lambda:GaussianNB(var_smoothing=1e-8),
        "DecisionTree":lambda:DecisionTreeClassifier(max_depth=5,min_samples_leaf=3,**args),
        "AdaBoost":lambda:AdaBoostClassifier(n_estimators=80,learning_rate=.05,**args),
        "HistGBM":lambda:HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.05,
            l2_regularization=1,early_stopping=False,**args),
        "MLP":lambda:MLPClassifier(hidden_layer_sizes=(32,16),max_iter=300,early_stopping=True,
            validation_fraction=.15,tol=1e-3,**args),
        "BalancedRF":lambda:BalancedRandomForestClassifier(n_estimators=120,min_samples_leaf=2,
            sampling_strategy="all",replacement=True,bootstrap=False,n_jobs=1,**args),
        "EasyEnsemble":lambda:EasyEnsembleClassifier(n_estimators=5,
            estimator=AdaBoostClassifier(n_estimators=50,learning_rate=.1,**args),n_jobs=1,**args),
        "RUSBoost":lambda:RUSBoostClassifier(n_estimators=80,learning_rate=.1,**args),
        "BalancedBagging":lambda:BalancedBaggingClassifier(n_estimators=20,
            estimator=DecisionTreeClassifier(max_depth=5,**args),n_jobs=1,**args),
    }
    return factories[name]()


def fit_classifier(name,balance,x,y,seed=SEED):
    if name in INTERNAL_BALANCED and balance!="none":
        raise Incompatible("Model already balances internally; external resampling/weighting intentionally not combined.")
    model=make_model(name,seed); kwargs={}
    if balance=="class_weight":
        if "class_weight" in model.get_params():
            model.set_params(class_weight="balanced")
        elif "sample_weight" in inspect.signature(model.fit).parameters:
            kwargs["sample_weight"]=compute_sample_weight("balanced",y)
        else:
            raise Incompatible(f"{name} does not support class_weight or sample_weight.")
    model.fit(x,y,**kwargs)
    return model


def sampling(ctx,selected,balance,seed):
    m=subset_mixed(ctx.mixed,ctx.cols,selected)
    enc,groups=fit_encoder(m,selected)
    x=enc.transform(m); y=ctx.y.copy(); steps=[]
    def apply(sampler,a,b,label):
        old=counts(b); start=time.monotonic(); a,b=sampler.fit_resample(a,b)
        steps.append({"name":label,"before":old,"after":counts(b),"seconds":time.monotonic()-start})
        if len(np.unique(b))!=2 or min(Counter(b).values())<2:
            raise Incompatible(f"{label} left fewer than two observations in a class.")
        return np.asarray(a),np.asarray(b,dtype=int)
    if balance.startswith("smotenc") or balance=="smoten_categorical_only":
        n=len(selected); categorical=[i for i,c in enumerate(selected) if c not in NUMERIC]+list(range(n,2*n))
        if balance=="smoten_categorical_only":
            if any(c in NUMERIC for c in selected):
                raise Incompatible("SMOTEN requires entirely categorical selected features; continuous measurements are not relabeled as categories.")
            sampler=SMOTEN(k_neighbors=3,random_state=seed)
        else:
            if not any(c in NUMERIC for c in selected):
                raise Incompatible("SMOTENC needs continuous features; SMOTEN is separately registered for categorical-only subsets.")
            sampler=SMOTENC(categorical_features=categorical,k_neighbors=3,random_state=seed)
        mm,y=apply(sampler,m,y,balance.split("_")[0]); x=enc.transform(mm)
        if balance=="smotenc_tomek":
            x,y=apply(TomekLinks(sampling_strategy="all",n_jobs=1),x,y,"tomek_all")
        if balance=="smotenc_enn":
            x,y=apply(EditedNearestNeighbours(sampling_strategy="all",n_neighbors=3,n_jobs=1),x,y,"enn_all")
    else:
        sm=lambda:SMOTE(k_neighbors=3,random_state=seed)
        iht=lambda:InstanceHardnessThreshold(estimator=RandomForestClassifier(n_estimators=50,
            min_samples_leaf=3,n_jobs=1,random_state=seed),cv=3,n_jobs=1,random_state=seed)
        samplers={
            "none":[],"class_weight":[],"random_over":[RandomOverSampler(random_state=seed)],
            "random_under":[RandomUnderSampler(random_state=seed)],"smote_encoded":[sm()],
            "borderline1_encoded":[BorderlineSMOTE(kind="borderline-1",k_neighbors=3,random_state=seed)],
            "borderline2_encoded":[BorderlineSMOTE(kind="borderline-2",k_neighbors=3,random_state=seed)],
            "svmsmote_encoded":[SVMSMOTE(k_neighbors=3,random_state=seed)],
            "adasyn_encoded":[ADASYN(n_neighbors=3,random_state=seed)],
            "kmeans_smote_encoded":[KMeansSMOTE(k_neighbors=3,random_state=seed,n_jobs=1,
                kmeans_estimator=MiniBatchKMeans(n_clusters=4,n_init=3,batch_size=64,random_state=seed),cluster_balance_threshold=0.)],
            "smote_tomek_encoded":[SMOTETomek(smote=sm(),random_state=seed,n_jobs=1)],
            "smote_enn_encoded":[SMOTEENN(smote=sm(),random_state=seed,n_jobs=1)],
            "tomek":[TomekLinks(sampling_strategy="all",n_jobs=1)],
            "enn":[EditedNearestNeighbours(sampling_strategy="all",n_jobs=1)],
            "renn":[RepeatedEditedNearestNeighbours(sampling_strategy="all",max_iter=20,n_jobs=1)],
            "allknn":[AllKNN(sampling_strategy="all",n_jobs=1)],
            "nearmiss1":[NearMiss(version=1,n_jobs=1)],"nearmiss2":[NearMiss(version=2,n_jobs=1)],
            "nearmiss3":[NearMiss(version=3,n_jobs=1)],"iht":[iht()],
            "one_sided":[OneSidedSelection(random_state=seed,n_jobs=1)],
            "neighbourhood_cleaning":[NeighbourhoodCleaningRule(n_jobs=1)],
            "condensed_nn":[CondensedNearestNeighbour(random_state=seed,n_jobs=1)],
            "cluster_centroids_encoded":[ClusterCentroids(random_state=seed,
                estimator=MiniBatchKMeans(n_init=3,batch_size=64,random_state=seed))],
            "iht_tomek":[iht(),TomekLinks(sampling_strategy="all",n_jobs=1)],
            "random_over_tomek":[RandomOverSampler(random_state=seed),TomekLinks(sampling_strategy="all",n_jobs=1)],
        }
        if balance not in samplers:
            raise ValueError(balance)
        for sampler in samplers[balance]:
            x,y=apply(sampler,x,y,type(sampler).__name__)
    invalid=np.zeros(len(x),dtype=bool)
    for i,c in enumerate(selected):
        g=groups[i]
        invalid |= ~np.isclose(x[:,g[-1]],np.round(x[:,g[-1]]),atol=1e-7)
        if c not in NUMERIC:
            values=x[:,g[:-1]]
            invalid |= np.any(~np.isclose(values,np.round(values),atol=1e-7),axis=1)
            invalid |= ~np.isclose(values.sum(axis=1),1.,atol=1e-7)
    audit={"method":balance,"before":counts(ctx.y),"after":counts(y),"steps":steps,
        "rows_with_fractional_category_or_missing_flags":int(invalid.sum()),
        "encoded_interpolation_exploratory":balance.endswith("_encoded")}
    assert np.isfinite(x).all()
    return x,y,enc,groups,audit


def metric_values(y,p,threshold=.5):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return {"auroc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
        "accuracy":(tp+tn)/len(y),"balanced_accuracy":(sens+spec)/2,"sensitivity":sens,"specificity":spec,
        "precision":tp/(tp+fp) if tp+fp else 0.,"npv":tn/(tn+fn) if tn+fn else 0.,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,"mcc":float(matthews_corrcoef(y,pred)),
        "brier":float(brier_score_loss(y,p)),"log_loss":float(log_loss(y,p,labels=[0,1])),
        "tp":tp,"tn":tn,"fp":fp,"fn":fn,"n":len(y),"positives":int(y.sum())}


def compress_p(p):
    return zlib.compress(np.asarray(p,dtype="<f8").tobytes())


def decompress_p(blob):
    return np.frombuffer(zlib.decompress(blob),dtype="<f8").copy()


def fit_one(name,balance,xt,yt,xv,yv,tag=None):
    WARNING_CONTEXT.tag = tag or {"model":name,"balance":balance}
    t=time.monotonic()
    try:
        # Python warning filters are process-global, so do not manipulate them in threads.
        model=fit_classifier(name,balance,xt,yt)
        assert list(model.classes_)==[0,1]
        p=model.predict_proba(xv)[:,1].astype(float)
        return {"model":name,"status":"success","metrics":metric_values(yv,p),"p":p,
                "seconds":time.monotonic()-t,"error":""}
    except Exception as exc:
        return {"model":name,"status":"skipped" if isinstance(exc,Incompatible) else "failed",
                "metrics":{},"p":None,"seconds":time.monotonic()-t,
                "error":f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"}


def fit_bundle(x,y,fs,balance,model_name,seed):
    ctx=SelectionContext(x,y,seed); selected,detail=ctx.select(fs)
    xt,yt,encoder,groups,audit=sampling(ctx,selected,balance,seed)
    # Refitting the independent column transformers on this exact same training
    # partition/subset produces the same values, without requiring unused columns.
    prep=fit_preprocessor(x[selected])
    check=encoder.transform(mixed_transform(prep,x[selected]))
    old=encoder.transform(subset_mixed(ctx.mixed,ctx.cols,selected))
    assert np.allclose(check,old,rtol=0,atol=1e-10)
    names=VOTE_MEMBERS if model_name=="SoftVote" else [model_name]
    models=[fit_classifier(n,balance,xt,yt) for n in names]
    return {"preprocessor":prep,"encoder":encoder,"models":models,"model_names":names,
            "features":selected,"selection":detail,"sampling":audit,"configuration":{"fs":fs,"balance":balance,"model":model_name}}


def bundle_predict(bundle,x):
    m=mixed_transform(bundle["preprocessor"],x[bundle["features"]])
    z=bundle["encoder"].transform(m)
    return np.mean([model.predict_proba(z)[:,1].astype(float) for model in bundle["models"]],axis=0)


def open_db(path):
    db=sqlite3.connect(path); db.row_factory=sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL"); db.execute("PRAGMA synchronous=NORMAL")
    db.execute("""CREATE TABLE IF NOT EXISTS runs (
        fold INTEGER, fs TEXT, balance TEXT, model TEXT, status TEXT, selected TEXT,
        n_features INTEGER, seconds REAL, metrics TEXT, probability BLOB, error TEXT, audit TEXT,
        PRIMARY KEY(fold,fs,balance,model))""")
    db.execute("""CREATE TABLE IF NOT EXISTS selectors (
        fold INTEGER, fs TEXT, status TEXT, detail TEXT, error TEXT, PRIMARY KEY(fold,fs))""")
    db.commit(); return db


def store_run(db,fold,fs,balance,row,selected,audit):
    blob=compress_p(row["p"]) if row.get("p") is not None else None
    db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (fold,fs,balance,row["model"],row["status"],json_text(selected),len(selected),row["seconds"],
         json_text(row["metrics"]),blob,row.get("error",""),json_text(audit)))


def row_result(row):
    return {"model":row["model"],"status":row["status"],"metrics":json.loads(row["metrics"]),
            "p":decompress_p(row["probability"]) if row["probability"] is not None else None,
            "seconds":row["seconds"],"error":row["error"]}


def write_table(path, rows):
    if not rows:
        Path(path).write_text("",encoding="utf-8"); return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def export_results(db,out,fs_names,balances,models,folds,search_y,include_predictions=False):
    by_config={}; raw_rows=[]; selector_rows=[]
    for row in db.execute("SELECT * FROM runs ORDER BY fold,fs,balance,model"):
        metrics=json.loads(row["metrics"])
        raw_rows.append({k:row[k] for k in ["fold","fs","balance","model","status","n_features","seconds","selected","error"]}|metrics)
        by_config.setdefault((row["fs"],row["balance"],row["model"]),[]).append(dict(row))
    write_table(out/"all_fold_results.csv",raw_rows)
    with (out/"selected_features_by_fold.jsonl").open("w",encoding="utf-8") as f:
        for row in db.execute("SELECT * FROM selectors ORDER BY fold,fs"):
            obj=dict(row); obj["detail"]=json.loads(obj["detail"]); f.write(json_text(obj)+"\n")
    # One audit per fold/selector/balancer, avoiding model-repeated records.
    with (out/"sampling_audit.jsonl").open("w",encoding="utf-8") as f:
        for row in db.execute("SELECT fold,fs,balance,audit FROM runs GROUP BY fold,fs,balance"):
            obj=dict(row); obj["audit"]=json.loads(obj["audit"]); f.write(json_text(obj)+"\n")
    summaries=[]
    for fs,balance,model in itertools.product(fs_names,balances,models):
        rows=by_config.get((fs,balance,model),[]); good=[r for r in rows if r["status"]=="success"]
        status=("complete" if len(good)==len(folds) else "pending" if not rows else
                "partial" if len(rows)<len(folds) else "ineligible_failed_or_skipped")
        r={"feature_selection":fs,"balancing":balance,"model":model,"status":status,
           "success_folds":len(good),"failed_folds":sum(v["status"]=="failed" for v in rows),
           "skipped_folds":sum(v["status"]=="skipped" for v in rows),
           "pending_folds":len(folds)-len(rows),"expected_folds":len(folds)}
        if good:
            r["mean_selected_features"]=float(np.mean([v["n_features"] for v in good]))
            r["total_classifier_seconds"]=float(sum(v["seconds"] for v in good))
            ms=[json.loads(v["metrics"]) for v in good]
            for key in ["auroc","average_precision","accuracy","balanced_accuracy","sensitivity","specificity","precision","npv","f1","mcc","brier","log_loss"]:
                a=[v[key] for v in ms]; r[f"mean_{key}"]=float(np.mean(a)); r[f"sd_{key}"]=float(np.std(a,ddof=1)) if len(a)>1 else 0.
        if status=="complete":
            p=np.full(len(search_y),np.nan)
            for row in good:
                spec=folds[row["fold"]-1]; vals=decompress_p(row["probability"])
                assert len(vals)==len(spec["validation_positions"])
                p[spec["validation_positions"]]=vals
            assert np.isfinite(p).all()
            r.update({"pooled_oof_"+k:v for k,v in metric_values(search_y,p).items()})
        summaries.append(r)
    summaries.sort(key=lambda r:(r["status"]!="complete",-r.get("mean_auroc",-1),
                                r.get("mean_selected_features",1000),r["feature_selection"],r["balancing"],r["model"]))
    for i,r in enumerate(summaries,1):
        r["display_rank"]=i
        r["score_use"]="development search; maximum is selection-optimistic, not independent test performance"
    write_table(out/"all_combinations.csv",summaries)
    write_table(out/"top_50_development.csv",[r for r in summaries if r["status"]=="complete"][:50])
    s=pd.DataFrame(summaries)
    if "mean_auroc" in s:
        pivots=out/"comparisons_by_model"; pivots.mkdir(exist_ok=True)
        for model in models:
            q=s[(s.model==model)&(s.status=="complete")]
            if len(q):
                q.pivot(index="feature_selection",columns="balancing",values="mean_auroc").to_csv(pivots/f"{model}.csv")
    if include_predictions:
        with gzip.open(out/"all_cv_predictions.csv.gz","wt",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["feature_selection","balancing","model","fold","source_row","target","probability_appendicitis"])
            for rows in by_config.values():
                for row in rows:
                    if row["status"]!="success": continue
                    spec=folds[row["fold"]-1]; p=decompress_p(row["probability"])
                    for pos,source_row,prob in zip(spec["validation_positions"],spec["validation_source_rows"],p):
                        w.writerow([row["fs"],row["balance"],row["model"],row["fold"],source_row,int(search_y[pos]),format(prob,".17g")])
    return summaries


def archive_results(db,out,archive,status):
    """Consistent DB backup, then atomically replace the ZIP outside its own input tree."""
    db.commit(); status={**status,"archive_updated_at_utc":stamp()}
    save_json(out/"run_status.json",status)
    temp=out/"checkpoint.sqlite.tmp"; backup=sqlite3.connect(temp)
    try: db.backup(backup)
    finally: backup.close()
    temp.replace(out/"checkpoint.sqlite")
    files=[p for p in out.rglob("*") if p.is_file() and not p.name.startswith("runtime.sqlite")
           and not p.name.endswith(".tmp") and ".mpl-cache" not in p.parts and "__pycache__" not in p.parts]
    inventory={str(p.relative_to(out)): {"bytes":p.stat().st_size,"sha256":digest(p)}
               for p in files if p.name!="archive_inventory.json"}
    save_json(out/"archive_inventory.json",inventory)
    files=[p for p in files if p.name!="archive_inventory.json"]+[out/"archive_inventory.json"]
    zip_temp=archive.with_suffix(".zip.tmp")
    with zipfile.ZipFile(zip_temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in files:
            z.write(p,arcname=str(Path(out.name)/p.relative_to(out)))
    zip_temp.replace(archive)
    return status


def fetch_data(out,cfg):
    data=out/"data"; data.mkdir(exist_ok=True)
    for name,url in URLS.items():
        destination=data/name
        source=cfg.get("DEVELOPMENT_CSV" if "development" in name else "EXTERNAL_CSV","")
        if not destination.exists() and source:
            shutil.copy2(source,destination)
        if not destination.exists():
            root=Path("/kaggle/input")
            options=[name,"app_data.csv" if "development" in name else "app_data_ext.csv"]
            matches=[p for pattern in options for p in (root.rglob(pattern) if root.exists() else [])]
            for p in matches:
                if digest(p)==HASHES[name]:
                    shutil.copy2(p,destination); break
        if not destination.exists():
            print(f"Downloading public source: {name}",flush=True)
            request=urllib.request.Request(url,headers={"User-Agent":"appendicitis-research/1.0"})
            with urllib.request.urlopen(request,timeout=90) as response:
                content=response.read()
            destination.write_bytes(content)
        if digest(destination)!=HASHES[name]:
            raise RuntimeError(f"Wrong/changed source file: {name}. Expected the matched 430/301 release; refusing silent dataset replacement.")
    save_json(out/"input_source_manifest.json",{"urls":URLS,"sha256":HASHES,
        "citation":"Marcinkevics et al. 2025, doi:10.3389/fped.2025.1587488",
        "repository":"https://github.com/i6092467/pediatric-appendicitis-ml-ext",
        "license":"CC BY-NC 4.0 as stated by the source repository",
        "correction_code":"https://raw.githubusercontent.com/i6092467/pediatric-appendicitis-ml-ext/main/utils/preproc_utils.py"})
    return data


def bootstrap_report(y,p,thresholds,n=1000,seed=SEED):
    rng=np.random.default_rng(seed); sampled=[]
    for _ in range(n):
        idx=rng.integers(0,len(y),len(y))
        if len(np.unique(y[idx]))!=2: continue
        sampled.append(idx)
    output=[]
    for label,threshold in thresholds.items():
        row={"threshold_rule":label,"threshold":float(threshold),**metric_values(y,p,threshold)}
        boot=[metric_values(y[i],p[i],threshold) for i in sampled]
        for key in ["auroc","average_precision","accuracy","balanced_accuracy","sensitivity","specificity","precision","f1","brier"]:
            row[key+"_ci_low"],row[key+"_ci_high"]=map(float,np.quantile([b[key] for b in boot],[.025,.975]))
        output.append(row)
    return output


def plots(out,summaries,test_y,test_p,external_y,external_p,bundle,test_x):
    os.environ.setdefault("MPLCONFIGDIR",str(out/".mpl-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    chosen=[r for r in summaries if r["status"]=="complete"][:25]
    fig,ax=plt.subplots(figsize=(15,11))
    labels=[f"{r['feature_selection']} | {r['balancing']} | {r['model']}" for r in chosen]
    ax.errorbar([r["mean_auroc"] for r in chosen],range(len(chosen)),
        xerr=[r["sd_auroc"] for r in chosen],fmt="o",capsize=2,color="#2171b5")
    ax.set(yticks=range(len(chosen)),yticklabels=labels,xlabel="Development CV mean AUROC ± fold SD (selection scores)",
        title="Top 25 of the registered method grid — independent tests reported separately")
    ax.invert_yaxis(); ax.tick_params(axis="y",labelsize=7); fig.tight_layout()
    fig.savefig(out/"top25_development.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5))
    for label,y,p,color in [("Internal holdout",test_y,test_p,"#2171b5"),("External hospital",external_y,external_p,"#d95f02")]:
        fpr,tpr,_=roc_curve(y,p); axes[0].plot(fpr,tpr,label=f"{label} AUC {roc_auc_score(y,p):.3f}",color=color)
        prec,rec,_=precision_recall_curve(y,p); axes[1].plot(rec,prec,label=f"{label} AP {average_precision_score(y,p):.3f}",color=color)
        axes[1].axhline(y.mean(),ls=":",color=color,alpha=.5)
        obs,pred=calibration_curve(y,p,n_bins=5,strategy="quantile"); axes[2].plot(pred,obs,"o-",label=label,color=color)
    axes[0].plot([0,1],[0,1],":",color="gray"); axes[2].plot([0,1],[0,1],":",color="gray")
    axes[0].set(xlabel="False positive rate",ylabel="Sensitivity",title="Locked winner: ROC")
    axes[1].set(xlabel="Sensitivity",ylabel="Precision",title="Positive class = appendicitis")
    axes[2].set(xlabel="Model probability",ylabel="Observed appendicitis fraction",title="Calibration; ideal is diagonal")
    for ax in axes: ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out/"winner_evaluation.png",dpi=150); plt.close(fig)
    # Explain the selected search-trained model on its untouched internal holdout.
    baseline=roc_auc_score(test_y,test_p); rng=np.random.default_rng(SEED+91); imp=[]
    for c in bundle["features"]:
        losses=[]
        for _ in range(5):
            shuffled=test_x.copy(); shuffled[c]=test_x[c].iloc[rng.permutation(len(test_x))].to_numpy()
            losses.append(baseline-roc_auc_score(test_y,bundle_predict(bundle,shuffled)))
        imp.append({"feature":c,"heldout_auroc_loss":float(np.mean(losses)),"repeat_sd":float(np.std(losses))})
    write_table(out/"winner_internal_holdout_permutation.csv",imp)


def final_evaluation(db,out,data,cfg,summaries,x,y,search_ids,holdout_ids,folds):
    eligible=[r for r in summaries if r["status"]=="complete"]
    if not eligible: raise RuntimeError("No configuration succeeded in all registered CV folds.")
    winner=eligible[0]; fs,balance,model=winner["feature_selection"],winner["balancing"],winner["model"]
    lock={"locked_at_utc":stamp(),"winner":winner,
        "selection":"Highest mean development CV AUROC; then fewer mean selected columns; then lexical configuration order.",
        "external_was_used_to_choose_winner":False,
        "internal_holdout_used_to_choose_winner":False,"reuses_external_cohort_from_prior_pilot":True}
    # Use the selected configuration's development OOF predictions for a secondary cutoff.
    oof=np.full(len(search_ids),np.nan)
    for r in db.execute("SELECT fold,probability FROM runs WHERE fs=? AND balance=? AND model=? AND status='success'",(fs,balance,model)):
        oof[folds[r["fold"]-1]["validation_positions"]]=decompress_p(r["probability"])
    assert np.isfinite(oof).all()
    _,tpr,cutoffs=roc_curve(y[search_ids],oof,drop_intermediate=False)
    threshold=float(np.max(cutoffs[(tpr>=.90)&np.isfinite(cutoffs)]))
    lock["secondary_cutoff_for_90pct_development_sensitivity"]=threshold
    save_json(out/"winner_lock.json",lock)
    print(f"WINNER LOCKED from development only: {fs} / {balance} / {model}",flush=True)
    search_bundle=fit_bundle(x.iloc[search_ids],y[search_ids],fs,balance,model,SEED+1000)
    joblib.dump(search_bundle,out/"winner_search344_model.joblib",compress=3)
    test_p=bundle_predict(search_bundle,x.iloc[holdout_ids])
    pd.DataFrame({"source_row":holdout_ids,"target":y[holdout_ids],"probability_appendicitis":test_p}).to_csv(
        out/"internal_holdout_predictions.csv",index=False,float_format="%.17g")
    # Selection is finished. Refit the fixed method/configuration on all 430.
    all_bundle=fit_bundle(x,y,fs,balance,model,SEED+2000)
    joblib.dump(all_bundle,out/"winner_all430_model.joblib",compress=3)
    save_json(out/"winner_selected_features.json",{"search_344":search_bundle["selection"],"refit_430":all_bundle["selection"],
        "search_sampling":search_bundle["sampling"],"refit_sampling":all_bundle["sampling"]})
    bx,fix=corrections(pd.read_csv(data/"appendicitis-external.csv",usecols=FEATURES))
    assert len(bx)==301
    external_p=bundle_predict(all_bundle,bx)
    frozen=out/"external_predictions_frozen.csv"
    pd.DataFrame({"source_row":np.arange(len(bx)),"probability_appendicitis":external_p}).to_csv(
        frozen,index=False,float_format="%.17g")
    save_json(out/"external_prediction_freeze.json",{"frozen_at_utc":stamp(),"predictions_sha256":digest(frozen),
        "winner_lock_sha256":digest(out/"winner_lock.json"),"model_sha256":digest(out/"winner_all430_model.joblib"),
        "external_corrections":fix,"external_targets_parsed_for_evaluation_yet":False})
    target=pd.read_csv(data/"appendicitis-external.csv",usecols=[TARGET])[TARGET].map({"appendicitis":1,"noAppendicitis":0})
    assert target.notna().all(); ey=target.to_numpy(dtype=int)
    assert counts(ey)=={"0":71,"1":230}
    pd.DataFrame({"source_row":np.arange(len(bx)),"target":ey,"probability_appendicitis":external_p,
        "prediction_at_0_5":(external_p>=.5).astype(int)}).to_csv(out/"external_predictions_scored.csv",index=False,float_format="%.17g")
    results=[]
    for cohort,yy,pp in [("internal_holdout_86",y[holdout_ids],test_p),("external_301",ey,external_p)]:
        for row in bootstrap_report(yy,pp,{"0.5":.5,"development_90pct_sensitivity":threshold},int(cfg["BOOTSTRAPS"])):
            results.append({"cohort":cohort,**row})
    write_table(out/"winner_test_metrics.csv",results)
    save_json(out/"winner_test_metrics.json",results)
    save_json(out/"winner_model_manifest.json",{n:{"sha256":digest(out/n)} for n in ["winner_search344_model.joblib","winner_all430_model.joblib"]})
    try:
        plots(out,summaries,y[holdout_ids],test_p,ey,external_p,search_bundle,x.iloc[holdout_ids])
    except Exception:
        (out/"plot_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
    # Reload the standard-object bundle and verify its frozen predictions.
    reloaded=joblib.load(out/"winner_all430_model.joblib")
    assert np.allclose(bundle_predict(reloaded,bx),external_p,rtol=0,atol=1e-12)
    for name,expected in HASHES.items(): assert digest(data/name)==expected
    save_json(out/"final_verification.json",{"completed_at_utc":stamp(),"reloaded_model_matches_frozen_predictions":True,
        "source_hashes_unchanged":True,"external_only_evaluates_locked_winner":True,
        "features_selected_with_training_only":True,"search_rows":len(search_ids),"holdout_rows":len(holdout_ids),
        "external_rows":len(ey),"external_is_followup_validation_after_prior_pilot":True})
    return winner,results


def write_readme(out,cfg,status,summary=None,tests=None):
    text=["# Appendicitis feature-selection / balancing / model experiment", "",
        f"Engine {VERSION}; generated {stamp()}. Status: {status['status']}.", "",
        "## Read this first", "",
        "This is a broad method-family screen with fixed, explicitly saved settings, not every published algorithm or all hyperparameters. `all_combinations.csv` lists the ENTIRE registered grid, including pending, failed and incompatible configurations. Only configurations with successful predictions in every CV fold are eligible to win. A partial ZIP is a checkpoint, not a completed research result.", "",
        "The source is the earlier matched Regensburg 430 / Düsseldorf 301 release, not the overlapping 782-row release. Target: recorded DiagnosisByCriteria, appendicitis=1. Inputs exclude other outcomes and unavailable TissuePerfusion. Author-supported deterministic feature corrections: 26.9→36.9 C once in Regensburg; WBC>1000 divided by 1000 for 25 Düsseldorf rows. Raw source files/hashes remain unchanged.", "",
        "## Validation design", "",
        "A stratified 80/20 split reserves 86 Regensburg patients for one internal holdout evaluation in THIS new run. These source patients were already studied in the earlier pilot; this is not a newly collected confirmation cohort. The remaining 344 undergo five-fold CV (or the explicitly configured fold count) for ALL feature-selector / balancer / model comparisons. Every selector, imputer, scaler, encoder and sampler uses its training partition only. No validation/test rows are resampled. Column-based transforms can be cached/shared between candidates within the same training fold; they are never shared across folds.", "",
        "This is a search-plus-holdout design, a deliberate change from the smaller pilot's 5-outer/3-inner nested design to make the much larger matrix practical. The maximum search CV score is optimistic after comparing many candidates: report the untouched internal holdout and external results separately, without selecting another winner based on them. Some selectors themselves use nested three-fold training-only checks. Model settings are fixed; no hidden hyperparameter optimization occurs.", "",
        "Choose the largest mean development-fold AUROC, then fewer mean source features, then lexical configuration order. The holdout is evaluated after this lock. The same configuration is then refitted on all 430, which may select a different subset from those additional training patients. Only this final winner receives external predictions. External probabilities are frozen before external labels are parsed by the evaluation function. The secondary cutoff targeting >=90% sensitivity comes ONLY from the 344-patient development OOF predictions; it does not guarantee 90% on the tests.", "",
        "Düsseldorf was already examined in the earlier pilot. This new external score is FOLLOW-UP validation on a reused cohort, not a fresh independent confirmation or evidence from a third hospital. Prior pilot knowledge can influence research choices even though this code never uses external outcomes in candidate selection.", "",
        "## Meaning of the methods", "",
        "The 29 feature configurations include manual 37/34/22 controls; variance/correlation filters; MI, ANOVA and chi-square ranking at explicit budgets; RF/ExtraTrees importance; L1/elastic-net nonzero selection; grouped RFE with LR/RF; forward sequential selection with internal CV; grouped RF RFE selecting between 8/15/22 by internal CV; internal cross-fitted RF permutation ranking; MI plus redundancy filtering; and MI→grouped RF-RFE. Original categorical variables and their missing flags stay grouped: counts refer to SOURCE columns, not dummy bits. This grouped implementation is documented in the saved engine; its RFECV arm checks three budgets, not every subset size. The hybrid MI/correlation method is a defined heuristic, not a claim to implement every mRMR variant. Zero-column selections are skipped without replacement.", "",
        "Native SMOTENC handles mixed features and binary missing flags before one-hot encoding. Native SMOTEN is registered but only compatible with entirely categorical selected source columns. Names ending `_encoded` explicitly denote exploratory interpolation/prototype generation in a numeric one-hot representation: synthetic dummy or missing-flag values can be fractional and are not invented clinically valid patient records. Their actual counts appear in `sampling_audit.jsonl`. These arms are distinct from native mixed-data SMOTENC. All are experimental training operations. Sampling ratios target equal classes where applicable; cleaning methods need not balance exactly.", "",
        "Class weighting uses class_weight when supported, otherwise training-only balanced sample_weight. Unsupported models are explicitly skipped. Internally balanced ensembles are only paired with `none` to avoid double balancing. SoftVote is an equal average of the SAME selector/balancer's LR/RF/GBM/XGBoost predictions, not a vote chosen from external scores. For the vote, fit-time accounting sums constituent fits; it does not represent additional independent training.", "",
        "## Scientific limits", "",
        "Some conservative-case reference diagnoses use clinical scores and appendix diameter. Including these can partly reproduce label construction. The 34/22 manual controls reduce direct overlap but cannot supply independently confirmed labels. Ultrasound availability and missingness differ by hospital. Median/mode imputation with explicit missing flags is fixed; the screen does not compare all imputation approaches. Impurity/coefficient selectors have their usual biases and correlated features can substitute for each other. One fixed seed/split cannot establish stability across sites or clinical benefit.", "",
        "AUROC is NOT accuracy. AP means average precision with appendicitis positive. Prevalence affects accuracy/AP; always-positive external accuracy/AP baseline is 230/301=76.4%. Report sensitivity, specificity, counts, calibration/Brier and uncertainty. Test bootstrap intervals condition on the fitted predictions and do not repeat the whole method search. No claim of clinical readiness, novelty or superiority follows automatically from this screen.", "",
        "## ZIP contents", "",
        "- all_combinations.csv: every registered configuration, mean/SD fold metrics, pooled OOF metrics and eligibility.",
        "- all_fold_results.csv: every attempted fold/configuration; errors and selected source columns.",
        "- all_cv_predictions.csv.gz: every successful attempted configuration's validation probabilities (exported at completion or a controlled stop).",
        "- selected_features_by_fold.jsonl / sampling_audit.jsonl: fold-specific choices, scores, sampling counts and encoded-synthesis diagnostics.",
        "- checkpoint.sqlite: consistent resumable DB containing all committed rows AND probabilities, including in periodic ZIPs without the large CSV export.",
        "- winner_lock.json / winner_test_metrics.csv / prediction files: only present after the grid is completed and a winner is locked.",
        "- winner_*_model.joblib: ONLY the chosen 344-trained and all-430-trained bundles; other thousands of models are represented by predictions/settings, rather than huge serialized copies.",
        "- models_configurations.json / config.json / requirements-resolved.txt / appendicitis_engine.py / run.log / warnings.jsonl: reproducibility and diagnostics.",
        "- archive_inventory.json: each archived file's SHA-256, excluding the inventory's own hash.", "",
        "## Resume and model use", "",
        "In the same Kaggle session rerun the SAME cell/configuration. In a new session attach the checkpoint ZIP as a Kaggle input, set RESUME_ZIP to its full path and run. Restore only your own produced archive. The launcher validates extraction paths. Configuration, source, engine and version hashes must match; changed experiments must use a separate run. Failed/skipped attempts are preserved on resume, not silently retried. The per-session MAX_HOURS limit stops before a new group; a single selector/model fit can finish after that limit. Periodic ZIPs reduce loss but cannot guarantee the last in-flight operation survives a forced platform shutdown.", "",
        "To predict later: import the saved appendicitis_engine module; joblib.load the chosen bundle; apply engine.corrections to new inputs, then engine.bundle_predict(bundle,frame). Bundles contain ordinary sklearn/xgboost objects in a dictionary. Load only model/ZIP files you trust. Correct original input columns/units and resolved library versions are required.", "",
        "Sources: https://github.com/i6092467/pediatric-appendicitis-ml-ext (data/code, CC BY-NC 4.0); https://doi.org/10.3389/fped.2025.1587488 ; https://scikit-learn.org/1.7/modules/feature_selection.html ; https://imbalanced-learn.org/stable/references/over_sampling.html ; https://imbalanced-learn.org/stable/references/under_sampling.html ; https://imbalanced-learn.org/stable/common_pitfalls.html ."]
    if summary is not None:
        text += ["", "## Development-chosen winner", "", "```json",json.dumps(summary,indent=2),"```"]
    if tests is not None:
        text += ["", "## Locked winner test results", "", "```json",json.dumps(tests,indent=2),"```"]
    (out/"READ_ME_FIRST.md").write_text("\n".join(text)+"\n",encoding="utf-8")


def main(cfg):
    import importlib.metadata
    started=time.monotonic(); cfg=dict(cfg)
    fs_names=cfg.get("FEATURE_SELECTION") or FS_METHODS
    balances=cfg.get("BALANCING") or BALANCERS
    models=cfg.get("MODELS") or MODELS
    for values,allowed in [(fs_names,FS_METHODS),(balances,BALANCERS),(models,MODELS)]:
        if len(set(values))!=len(values) or not set(values)<=set(allowed): raise ValueError("Unknown/duplicate registered method")
    if "SoftVote" in models and not set(VOTE_MEMBERS)<=set(models):
        raise ValueError("SoftVote requires LR, RF, GBM, XGBoost in MODELS.")
    folds_n=int(cfg.get("CV_FOLDS",5)); assert folds_n>=2
    versions={n:importlib.metadata.version(n) for n in ["numpy","pandas","scipy","scikit-learn","imbalanced-learn","xgboost","matplotlib","joblib","threadpoolctl"]}
    spec={"version":VERSION,"engine_sha256":digest(__file__),"source_hashes":HASHES,"seed":SEED,
          "cv_folds":folds_n,"holdout_fraction":.2,"selectors":fs_names,"balancers":balances,"models":models,
          "versions":versions,"bootstrap_resamples":int(cfg.get("BOOTSTRAPS",1000))}
    if cfg.get("RESUMED_EXPERIMENT_SIGNATURE") is not None and cfg["RESUMED_EXPERIMENT_SIGNATURE"]!=spec:
        raise RuntimeError("The attached checkpoint has different code, data, versions or method settings; refusing to silently start a new run as a resume.")
    run_id=hashlib.sha256(json_text(spec).encode()).hexdigest()[:12]
    base=Path(cfg.get("OUTPUT_BASE","/kaggle/working")).resolve(); base.mkdir(parents=True,exist_ok=True)
    out=base/f"appendicitis_run_{run_id}"; out.mkdir(exist_ok=True)
    archive=base/"appendicitis_results.zip"
    if (out/"config.json").exists():
        old=json.loads((out/"config.json").read_text(encoding="utf-8"))
        if old["experiment_signature"]!=spec: raise RuntimeError("Resume configuration/code/environment mismatch")
    save_json(out/"config.json",{"experiment_signature":spec,"user_options":cfg,"run_id":run_id})
    if Path(__file__).resolve()!=(out/"appendicitis_engine.py").resolve():
        shutil.copy2(__file__,out/"appendicitis_engine.py")
    (out/"requirements-resolved.txt").write_text("\n".join(f"{k}=={v}" for k,v in versions.items())+"\n",encoding="utf-8")
    model_parameters={n:make_model(n).get_params(deep=True) for n in models if n!="SoftVote"}
    # XGBoost's missing-value sentinel is NaN; describe that parameter in JSON
    # without allowing nonfinite experimental metrics or invalid JSON numbers.
    for params in model_parameters.values():
        for key,value in list(params.items()):
            if isinstance(value,(float,np.floating)) and not np.isfinite(value):
                params[key]=str(value)
    save_json(out/"models_configurations.json",model_parameters)
    # Recover the consistent checkpoint snapshot, never an archived live WAL DB.
    if not (out/"runtime.sqlite").exists() and (out/"checkpoint.sqlite").exists():
        shutil.copy2(out/"checkpoint.sqlite",out/"runtime.sqlite")
    db=open_db(out/"runtime.sqlite")
    previous=json.loads((out/"run_status.json").read_text(encoding="utf-8")) if (out/"run_status.json").exists() else {}
    if previous.get("status","").startswith("COMPLETE") and (out/"final_verification.json").exists():
        archive_results(db,out,archive,previous)
        print(f"Completed experiment already exists; no refit/external retest. ZIP: {archive}",flush=True)
        db.close(); return
    warning_lock=threading.Lock()
    def showwarning(message,category,filename,lineno,file=None,line=None):
        record={"time":stamp(),"category":category.__name__,"message":str(message),"context":getattr(WARNING_CONTEXT,"tag",{})}
        with warning_lock:
            with (out/"warnings.jsonl").open("a",encoding="utf-8") as f: f.write(json_text(record)+"\n")
    original_warning=warnings.showwarning; warnings.showwarning=showwarning
    warnings.simplefilter("always")
    def log(text):
        message=f"[{time.monotonic()-started:.0f}s] {text}"; print(message,flush=True)
        with (out/"run.log").open("a",encoding="utf-8") as f: f.write(message+"\n")
    expected=folds_n*len(fs_names)*len(balances)*len(models)
    status={"status":"STARTING","run_id":run_id,"expected_fold_attempts":expected,
        "registered_combinations":expected//folds_n,"prior_external_pilot_seen":True}
    full_folds=None; search_y=None; summary=None; final_tests=None; final_winner=None; failure=None
    try:
        data=fetch_data(out,cfg)
        frame=pd.read_csv(data/"appendicitis-development.csv")
        assert frame.shape==(430,41) and len(FEATURES)==len(set(FEATURES))==37
        mapped=frame[TARGET].map({"appendicitis":1,"noAppendicitis":0})
        assert mapped.notna().all(); y=mapped.to_numpy(dtype=int)
        assert counts(y)=={"0":184,"1":246}
        x,fix=corrections(frame[FEATURES]); save_json(out/"development_corrections.json",fix)
        search_ids,holdout_ids=train_test_split(np.arange(len(x)),test_size=.2,stratify=y,random_state=SEED)
        search_ids=np.sort(search_ids); holdout_ids=np.sort(holdout_ids)
        assert not set(search_ids)&set(holdout_ids) and len(search_ids)==344 and len(holdout_ids)==86
        sx=x.iloc[search_ids]; search_y=y[search_ids]
        split_pairs=list(StratifiedKFold(folds_n,shuffle=True,random_state=SEED+1).split(sx,search_y))
        full_folds=[{"fold":i+1,"training_positions":tr.tolist(),"validation_positions":va.tolist(),
            "training_source_rows":search_ids[tr].tolist(),"validation_source_rows":search_ids[va].tolist()}
            for i,(tr,va) in enumerate(split_pairs)]
        save_json(out/"fold_membership.json",{"development_search_rows":search_ids,"internal_holdout_rows":holdout_ids,
            "cv_folds":full_folds,"external_rows_not_in_any_training_partition":True})
        log(f"PLAN: {len(fs_names)} selectors × {len(balances)} balances × {len(models)} models = {expected//folds_n:,} combinations; {expected:,} fold attempts")
        status["status"]="RUNNING"; write_readme(out,cfg,status)
        archive_results(db,out,archive,status); last_zip=time.monotonic(); last_print=time.monotonic()
        deadline=started+float(cfg.get("MAX_HOURS",10))*3600; stopped=False
        for fold,(tr,va) in enumerate(split_pairs,1):
            if stopped: break
            log(f"Fold {fold}/{folds_n}: {len(tr)} training / {len(va)} validation")
            ctx=None
            for fs in fs_names:
                if stopped: break
                done=db.execute("SELECT COUNT(*) FROM runs WHERE fold=? AND fs=?",(fold,fs)).fetchone()[0]
                if done==len(balances)*len(models): continue
                if time.monotonic()>=deadline: stopped=True; break
                if ctx is None: ctx=SelectionContext(sx.iloc[tr],search_y[tr],SEED+fold)
                WARNING_CONTEXT.tag={"fold":fold,"feature_selection":fs,"stage":"selection"}
                cached=db.execute("SELECT * FROM selectors WHERE fold=? AND fs=?",(fold,fs)).fetchone()
                if cached:
                    detail=json.loads(cached["detail"]); selected=detail.get("selected",[])
                    fs_status,fs_error=cached["status"],cached["error"]
                else:
                    try:
                        selected,detail=ctx.select(fs); fs_status="success"; fs_error=""
                    except Exception as exc:
                        selected=[]; detail={"selected":[]}; fs_status="skipped" if isinstance(exc,Incompatible) else "failed"
                        fs_error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
                    db.execute("INSERT OR REPLACE INTO selectors VALUES (?,?,?,?,?)",(fold,fs,fs_status,json_text(detail),fs_error)); db.commit()
                for balance in balances:
                    if time.monotonic()>=deadline: stopped=True; break
                    existing={r["model"]:dict(r) for r in db.execute("SELECT * FROM runs WHERE fold=? AND fs=? AND balance=?",(fold,fs,balance))}
                    missing=[n for n in models if n not in existing]
                    if not missing: continue
                    WARNING_CONTEXT.tag={"fold":fold,"feature_selection":fs,"balance":balance,"stage":"sampling"}
                    try:
                        if fs_status!="success": raise Incompatible("Upstream feature-selection "+fs_status+": "+fs_error)
                        xt,yt,enc,groups,audit=sampling(ctx,selected,balance,SEED+fold)
                        vm=subset_mixed(mixed_transform(ctx.prep,sx.iloc[va]),ctx.cols,selected)
                        xv=enc.transform(vm); yv=search_y[va]
                        tags=lambda n:{"fold":fold,"feature_selection":fs,"balance":balance,"model":n,"stage":"classifier"}
                        todo=[n for n in missing if n!="SoftVote"]
                        with ThreadPoolExecutor(max_workers=int(cfg.get("WORKERS",2))) as pool:
                            tasks=[pool.submit(fit_one,n,balance,xt,yt,xv,yv,tags(n)) for n in todo]
                            new=[future.result() for future in tasks]
                        by_name={n:row_result(v) for n,v in existing.items()}
                        by_name.update({r["model"]:r for r in new})
                        if "SoftVote" in missing:
                            members=[by_name[n] for n in VOTE_MEMBERS]
                            if all(r["status"]=="success" for r in members):
                                p=np.mean([r["p"] for r in members],axis=0)
                                vote={"model":"SoftVote","status":"success","metrics":metric_values(yv,p),"p":p,
                                    "seconds":sum(r["seconds"] for r in members),"error":""}
                            else:
                                vote={"model":"SoftVote","status":"skipped","metrics":{},"p":None,"seconds":0.,
                                    "error":"At least one required LR/RF/GBM/XGBoost constituent failed or was incompatible."}
                            new.append(vote)
                        for row in new: store_run(db,fold,fs,balance,row,selected,audit)
                    except Exception as exc:
                        st="skipped" if isinstance(exc,Incompatible) else "failed"
                        error=f"Sampling/selection upstream {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
                        for n in missing:
                            store_run(db,fold,fs,balance,{"model":n,"status":st,"metrics":{},"p":None,"seconds":0.,"error":error},selected,{"upstream_error":error})
                    db.commit()
                    if time.monotonic()-last_print>20:
                        recorded=db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                        log(f"Committed {recorded:,}/{expected:,} fold attempts; current {fs} / {balance}"); last_print=time.monotonic()
                    if time.monotonic()-last_zip>float(cfg.get("ZIP_EVERY_MINUTES",15))*60:
                        recorded=db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
                        status.update(recorded_fold_attempts=recorded,elapsed_session_seconds=time.monotonic()-started)
                        archive_results(db,out,archive,status); last_zip=time.monotonic(); log("Periodic ZIP checkpoint saved")
        recorded=db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        complete=recorded==expected
        log("Exporting all registered configurations and successful validation predictions")
        summary=export_results(db,out,fs_names,balances,models,full_folds,search_y,include_predictions=True)
        status.update(recorded_fold_attempts=recorded,matrix_exhausted=complete,
            status="FINAL_EVALUATION" if complete else "PARTIAL_TIME_LIMIT")
        archive_results(db,out,archive,status)
        if complete:
            cfg["BOOTSTRAPS"]=int(cfg.get("BOOTSTRAPS",1000))
            final_winner,final_tests=final_evaluation(db,out,data,cfg,summary,x,y,search_ids,holdout_ids,full_folds)
            failed=db.execute("SELECT COUNT(*) FROM runs WHERE status='failed'").fetchone()[0]
            skipped=db.execute("SELECT COUNT(*) FROM runs WHERE status='skipped'").fetchone()[0]
            status.update(status="COMPLETE_WITH_FAILED_COMBINATIONS" if failed else "COMPLETE",
                failed_fold_attempts=failed,skipped_fold_attempts=skipped,completed_at_utc=stamp(),
                winner={k:final_winner[k] for k in ["feature_selection","balancing","model"]})
            log("COMPLETE: locked winner and both test evaluations saved")
            for r in final_tests:
                if r["threshold_rule"]=="0.5":
                    log(f"{r['cohort']}: AUC={r['auroc']:.4f}; accuracy={r['accuracy']:.3f}; sensitivity={r['sensitivity']:.3f}; specificity={r['specificity']:.3f}")
        else:
            log("Controlled time stop: no winner declared and no external predictions evaluated. Resume this ZIP to finish.")
    except KeyboardInterrupt:
        status["status"]="PARTIAL_INTERRUPTED"; log("Interrupted; saving committed work")
    except BaseException as exc:
        status.update(status="FAILED",fatal_error=f"{type(exc).__name__}: {exc}")
        (out/"fatal_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        log(status["fatal_error"]); failure=exc
    finally:
        try:
            status.update(recorded_fold_attempts=db.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
                elapsed_session_seconds=time.monotonic()-started)
            # Preserve committed work BEFORE potentially expensive CSV generation,
            # particularly when the notebook has just been interrupted.
            if status["status"] in ("PARTIAL_INTERRUPTED","FAILED"):
                write_readme(out,cfg,status,final_winner,final_tests)
                archive_results(db,out,archive,status)
            if full_folds is not None and search_y is not None and summary is None:
                try:
                    summary=export_results(db,out,fs_names,balances,models,full_folds,search_y,
                        include_predictions=status["status"] not in ("PARTIAL_INTERRUPTED","FAILED"))
                except Exception as exc:
                    status["csv_export_error"]=f"{type(exc).__name__}: {exc}"
                    (out/"export_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
            write_readme(out,cfg,status,final_winner,final_tests)
            archive_results(db,out,archive,status)
            log(f"DOWNLOAD / UPLOAD THIS FILE: {archive}")
        finally:
            db.close(); warnings.showwarning=original_warning
    if failure: raise failure
    return {"zip":str(archive),"status":status["status"],"output_directory":str(out)}
