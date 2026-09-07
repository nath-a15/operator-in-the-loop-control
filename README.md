**Repository for MSc Advanced Computing individual project (Imperial, 2026)**


There are three different folders. 

`cement_pc_sim_export/` is the reference simulator provided by Gigaton. It is untouched.

`pc-gym/` is a private fork of [PC-Gym](https://github.com/MaximilianB2/pc-gym) branched from [main](https://github.com/MaximilianB2/pc-gym/tree/main), commit [733215d](https://github.com/MaximilianB2/pc-gym/commit/733215d) (April 2026).

My changes are listed in `pc-gym/CHANGES_vs_upstream.patch`. The main contribution is the cement calcination model in `src/pcgym/model_classes.py`. The model is an adaptation of the Gigaton simulator to PC-Gym.

`oprr/` is the code used for my experiments.


**Set up**

Python version 3.12.8. `oprr/requirements.txt` shows the exact versions used. (jax, jaxlib, diffrax, equinox, do_mpc) are not used by this code, but PC-Gym imports them.

From the root, run:

```
pip install -r oprr/requirements.txt
```

`oprr/outputs/` already contains all the results. To reproduce the outputs, run the following commands in order:

from `oprr/chapter3`
```
python steady_state.py                    
python simulator_comparison.py             
python simulator_comparison.py --persona aggressive --schedule ramps   
```

from `oprr/chapter5`
```
python demos.py                          
python preferences.py generate
python preferences.py fit 
python preferences.py fit --epochs 500
python preferences.py fit --epochs 50000
python preferences.py fit --structure 2term
python preferences.py fit --structure misspec2
python clones.py 
python clones.py  --no-memory                          
python autonomous.py                     
python autonomous.py --structure 2term
python autonomous.py --structure misspec2
python tables.py             
```            

from `oprr`
```
python run_experiment.py 7.1
python run_experiment.py 7.2
python run_experiment.py 7.3
python run_experiment.py 7.4
python run_experiment.py 9.1 --lam 0       # and lam 0.3, 1, 3, 10
python run_experiment.py 9.3
python run_experiment.py 9.4 --lam 1       # and lam 3
python chapter7and9\tables.py             
```

Note that `clones.py` and `preferences.py` fit might not reproduce the exact same result on every machine given the torch training. Everything else is deterministic with the set-up above. 





