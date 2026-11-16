"""Small separate-seed illustration, not part of the validation benchmark."""
import json
from algorithm import Config
from experiment import one,settings,TECHNICAL_SEED
from baseline import NAMES

if __name__=='__main__':
    setting=dict(settings('primary')[0],n=1000,frac=.30,native=False)
    rows,trace,_=one(setting,0,TECHNICAL_SEED+99,Config(batch=32))
    print('Illustration of paid sequential chart completion:')
    for x in trace:
        if x['method']=='sequential_contrast':print(json.dumps(x))
    result=next(x for x in rows if x['method']=='sequential_contrast' and x['strength']==2.)
    print(json.dumps({'selected_rule':NAMES[result['chosen']],
                      'paid_cost':result['cost'],'budget':result['budget'],
                      'updates':result['waves'],'simulated_regret_pp':100*result['regret']},indent=2))
