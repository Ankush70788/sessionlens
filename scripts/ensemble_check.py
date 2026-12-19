"""Ensemble experiments (v9, v10 in results/iterations.json). Both were rejected."""
import sys, numpy as np, time
sys.path.insert(0,'.')
from sessionlens.data import load_split
from sessionlens.model import Config, EmotionModel, tune_thresholds
from sessionlens.metrics import evaluate
from sklearn.linear_model import SGDClassifier, RidgeClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB, MultinomialNB
tr_x,tr_y=load_split('train'); dv_x,dv_y=load_split('dev')
m=EmotionModel(Config(char_ngrams=(2,5),C=2.0)).fit(tr_x,tr_y)
Xtr=m._feats(tr_x); Xdv=m._feats(dv_x)
p_lr=m.clf.predict_proba(Xdv)
idx=np.random.default_rng(0).permutation(len(dv_x)); a,b=idx[:len(idx)//2],idx[len(idx)//2:]
def score(p,name):
    th=tune_thresholds(dv_y[a],p[a]); pr=(p[b]>=th).astype(int)
    e=pr.sum(1)==0; pr[e,p[b][e].argmax(1)]=1
    print(name, evaluate(dv_y[b],pr))
score(p_lr,'LR')
nb=OneVsRestClassifier(MultinomialNB(alpha=0.1),n_jobs=2).fit(Xtr,tr_y); p_nb=nb.predict_proba(Xdv)
score(p_nb,'NB'); 
from scipy.stats import rankdata
for w in (0.7,0.85): score(w*p_lr+(1-w)*p_nb,f'LR+NB w={w}')
sgd=OneVsRestClassifier(SGDClassifier(loss='modified_huber',alpha=2e-5,max_iter=30,random_state=0),n_jobs=2).fit(Xtr,tr_y)
p_s=sgd.predict_proba(Xdv); score(p_s,'SGD-mhuber')
for w in (0.5,0.7): score(w*p_lr+(1-w)*p_s,f'LR+SGD w={w}')
