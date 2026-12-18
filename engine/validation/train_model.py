"""Developer-only offline training; product inference has no ML dependency."""
import json, random, math
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from pulse_netcode.motion import trajectory
from pulse_netcode.learned import FEATURES,features,HISTORY_TICKS
from pulse_netcode.common import HZ,predict_position


def dataset(seeds):
    x=[]; y=[]
    for seed in seeds:
        w=trajectory(seed,1800,36); r=random.Random(seed^5432)
        for _ in range(1400):
            k=r.randrange(120,1700); j=r.randrange(1,37); g=k-r.randrange(9,110)
            state=w[k][j]; old=w[g][j]
            x.append(features(state,w[k-HISTORY_TICKS][j],old,g,k))
            # Assume arrival after 30–70 ms; compare correction vs no correction
            # during subsequent 100 ms. No oracle information enters features.
            delay=r.randrange(6,13)
            gains=[]
            for t in range(k+delay,k+delay+18,3):
                truth=w[t][j]; a=predict_position(old,g,t); b=predict_position(state,k,t)
                gains.append(math.hypot(truth[0]-a[0],truth[1]-a[1])-math.hypot(truth[0]-b[0],truth[1]-b[1]))
            y.append(sum(gains)/len(gains))
    return np.asarray(x),np.asarray(y)

if __name__=='__main__':
    seeds=list(range(1900,1912)); valid=list(range(2200,2204))
    X,y=dataset(seeds); V,z=dataset(valid)
    model=GradientBoostingRegressor(n_estimators=32,max_depth=3,learning_rate=.12,min_samples_leaf=40,random_state=42).fit(X,y)
    trees=[]
    for est in model.estimators_.ravel():
        t=est.tree_; trees.append([[int(t.feature[i]),float(t.threshold[i]),int(t.children_left[i]),int(t.children_right[i]),float(t.value[i,0,0])] for i in range(t.node_count)])
    meta={'features':list(FEATURES),'base':float(model.init_.constant_[0,0]),'learning_rate':model.learning_rate,'trees':trees,'train_seeds':seeds,'validation_seeds':valid,'train_rows':len(y),'validation_rows':len(z),'mae':float(np.mean(abs(model.predict(V)-z))),'constant_mae':float(np.mean(abs(np.mean(y)-z)))}
    Path('pulse_netcode/utility_model.json').write_text(json.dumps(meta,separators=(',',':')))
    from pulse_netcode.learned import LearnedRanker
    rank=LearnedRanker(); assert np.allclose([rank(v) for v in V],model.predict(V))
    print({k:v for k,v in meta.items() if k!='trees'})
