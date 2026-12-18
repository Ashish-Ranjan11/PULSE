HZ = 180

def _id(value):
    return type(value) is int and 1 <= value <= 0xffffffff

def predict_position(state, source, now):
    x,y,vx,vy = state
    dt=max(0.,min(.25,(now-source)/HZ))
    return x+vx*dt,y+vy*dt
