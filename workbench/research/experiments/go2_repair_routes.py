"""One causal entry choice per commanded gait. Offline evaluation only."""
if __package__:
    from .go2_compound_matrix import velocity
else:
    from go2_compound_matrix import velocity

# The D0 steering scales are fixed. Response is a joint-space correction.
D0_X = {'W':1.0552419142088323,'S':1.0492628928177956,'A':1.0194199500484225,
        'D':1.0194199500484225}


def reflect_command(request):
    """Map left/right pairs onto the same half of command space."""
    x,y,yaw=request
    return bool(y<0 if not x and y else yaw<0 if not x or y else False)


def fixed(case, path='D2'):
    key=case['key']
    out=dict(case,path=path,finish=True,reflect=reflect_command(case.get('cmd',velocity(key))),
             reflect_current=True,
             scales=[1.1,1.1,D0_X[key[0]]] if key[0] in D0_X else [1.,1.,1.])
    if case.get('dynamic'):
        out['release_arm_servo']=True
    out['event_stop']=dict(mode='transfer',power=4.5)
    # A turn places the outside front foot further from the final footprint.
    # Keep the straight-brake timing if yaw was already cancelled.
    out['turn_swing_speed']=1.32
    out.setdefault('reverse_stop',dict(mode='transfer',power=2.,short_swing=True))
    out.setdefault('reverse_turn',True)
    out.setdefault('lateral_stop',dict(mode='transfer',power=2.,short_swing=True))
    out.setdefault('lateral_limit',.23)
    out.update(stride_mm=0,joint_response=dict(variable=True,response=3.,multiply=[1.,.77,.22]))
    return out
