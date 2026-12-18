"""Small offline-trained tree ensemble, inference uses only present/past state."""
import json, math
from importlib.resources import files
from .common import HZ, predict_position

FEATURES=('error','velocity_difference','source_age','speed','acceleration',
          'error_growth','velocity_alignment','acceleration_alignment')
HISTORY_TICKS=9


def features(state, previous, old, version, tick):
    x,y=predict_position(old,version,tick)
    dx,dy=state[0]-x,state[1]-y
    dvx,dvy=state[2]-old[2],state[3]-old[3]
    ax,ay=state[2]-previous[2],state[3]-previous[3]
    error=math.hypot(dx,dy)
    px,py=predict_position(old,version,max(version,tick-HISTORY_TICKS))
    prev_error=math.hypot(previous[0]-px,previous[1]-py)
    return (error,math.hypot(dvx,dvy),(tick-version)/HZ,
            math.hypot(state[2],state[3]),math.hypot(ax,ay),error-prev_error,
            (dx*dvx+dy*dvy)/max(error,1e-8),
            (dx*ax+dy*ay)/max(error,1e-8))

class LearnedRanker:
    def __init__(self):
        data=json.loads(files(__package__).joinpath('utility_model.json').read_text())
        if data['features']!=list(FEATURES): raise ValueError('Feature mismatch')
        self.base=data['base']; self.rate=data['learning_rate']; self.trees=data['trees']
    def __call__(self,x):
        value=self.base
        for tree in self.trees:
            n=0
            while tree[n][0]>=0:
                f,threshold,left,right,_=tree[n]
                n=left if x[f]<=threshold else right
            value+=self.rate*tree[n][4]
        return value
