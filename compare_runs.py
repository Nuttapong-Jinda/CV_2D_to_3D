# compare two groups of training runs (one run per seed) using the per-cloud metrics saved by evaluate_metrics.py
# primary test: Welch's t-test on per-run means (the unit is a training run, not a chair)
# effect size: hierarchical bootstrap 95% CI (resample runs within each arm, and chairs shared by both arms)
# with only --a: per-run table, seed-to-seed SD, and how many seeds per arm the MDE needs
import argparse,glob,os
import numpy as np
import scipy.stats

parser = argparse.ArgumentParser()
parser.add_argument("--group",default="0",help="results_<group> to read")
parser.add_argument("--a",required=True,help="glob of run names for arm A (baseline), e.g. 'orig-s*-ft_it10000'")
parser.add_argument("--b",default=None,help="glob of run names for arm B")
parser.add_argument("--chairs",type=int,default=1356,help="number of test chairs the runs were evaluated on")
parser.add_argument("--mde",type=float,default=0.02,help="smallest difference in the primary metric that matters")
parser.add_argument("--boot",type=int,default=10000,help="bootstrap rounds")
opt = parser.parse_args()
# name, column in allMetrics, +1 if higher is better; the first one is the primary metric
METRICS = [("F@1%",2,+1),("accuracy",0,-1),("completeness",1,-1),("F@2%",3,+1),("legs",4,+1)] # legs: only when every run has it (newer evaluate_metrics.py)

def loadArm(pattern):
	files = sorted(glob.glob("results_{0}/metrics_{1}_{2}.npz".format(opt.group,pattern,opt.chairs)))
	assert files,"no runs match results_{0}/metrics_{1}_{2}.npz".format(opt.group,pattern,opt.chairs)
	runs = [np.load(f) for f in files]
	names = [os.path.basename(f)[len("metrics_"):-len("_{0}.npz".format(opt.chairs))] for f in files]
	return names,runs

def perChair(runs,col): # [runs,chairs]: mean over the 24 input views of each chair
	return np.stack([np.nanmean(r["allMetrics"][:,:,col],axis=1) for r in runs])

namesA,runsA = loadArm(opt.a)
METRICS = [m for m in METRICS if all(r["allMetrics"].shape[-1]>m[1] for r in runsA+(loadArm(opt.b)[1] if opt.b else []))]
for name,r in zip(namesA,runsA): print("A  {0:28s} ".format(name)+"  ".join("{0} {1:.4f}".format(m,np.nanmean(r["allMetrics"][:,:,c])) for m,c,_ in METRICS))
if opt.b is None:
	scores = perChair(runsA,METRICS[0][1]).mean(axis=1)
	if len(scores)<2: raise SystemExit("need at least 2 runs to estimate the seed-to-seed SD")
	sd = scores.std(ddof=1)
	print("\n{0}: mean {1:.4f}, SD between runs {2:.4f} (n={3})".format(METRICS[0][0],scores.mean(),sd,len(scores)))
	for s in [sd,2*sd]: # the SD from a few runs is rough, so also show the answer if it is twice as large
		print("  if SD = {0:.4f}: {1} seeds per arm for MDE {2} (alpha 0.05, power 0.8)".format(
			s,max(3,int(np.ceil(15.7*s**2/opt.mde**2))+1),opt.mde))
	raise SystemExit
namesB,runsB = loadArm(opt.b)
for name,r in zip(namesB,runsB): print("B  {0:28s} ".format(name)+"  ".join("{0} {1:.4f}".format(m,np.nanmean(r["allMetrics"][:,:,c])) for m,c,_ in METRICS))
for r in runsA[1:]+runsB: assert (r["CADs"]==runsA[0]["CADs"]).all(),"runs were evaluated on different chairs"

rng = np.random.default_rng(0)
results = []
for metric,col,better in METRICS:
	A,B = perChair(runsA,col),perChair(runsB,col)
	scoreA,scoreB = A.mean(axis=1),B.mean(axis=1)
	delta = scoreB.mean()-scoreA.mean()
	p = scipy.stats.ttest_ind(scoreB,scoreA,equal_var=False).pvalue if min(len(scoreA),len(scoreB))>=2 else np.nan
	boot = np.empty(opt.boot)
	for i in range(opt.boot):
		chairs = rng.integers(0,A.shape[1],A.shape[1])
		boot[i] = B[rng.integers(0,len(B),len(B))][:,chairs].mean()-A[rng.integers(0,len(A),len(A))][:,chairs].mean()
	results.append([metric,better,scoreA,scoreB,delta,np.percentile(boot,[2.5,97.5]),p])
# Holm correction over the secondary metrics only
secondary = sorted(range(1,len(results)),key=lambda i: results[i][6])
pAdj,running = {0:results[0][6]},0
for rank,i in enumerate(secondary):
	running = max(running,min(1.0,(len(secondary)-rank)*results[i][6]))
	pAdj[i] = np.nan if np.isnan(results[i][6]) else running

print("\nDelta = B - A.  Unit of analysis = training run (A: {0} runs, B: {1} runs)".format(len(runsA),len(runsB)))
print("{0:13s} {1:>15s} {2:>15s} {3:>8s} {4:>19s} {5:>8s} {6:>8s}".format("metric","A mean±SD","B mean±SD","Delta","95% CI (bootstrap)","p","p Holm"))
for i,(metric,better,sA,sB,delta,ci,p) in enumerate(results):
	sdA = sA.std(ddof=1) if len(sA)>1 else np.nan
	sdB = sB.std(ddof=1) if len(sB)>1 else np.nan
	print("{0:13s} {1:>15s} {2:>15s} {3:>+8.4f} {4:>19s} {5:>8.4f} {6:>8s}".format(
		metric+(" *" if i==0 else ""),"{0:.4f}±{1:.4f}".format(sA.mean(),sdA),"{0:.4f}±{1:.4f}".format(sB.mean(),sdB),
		delta,"[{0:+.4f}, {1:+.4f}]".format(*ci),p,"primary" if i==0 else "{0:.4f}".format(pAdj[i])))
metric,better,_,_,delta,ci,p = results[0]
print("\n* primary ({0}, higher is better): ".format(metric),end="")
if np.isnan(p): # one run in an arm: the CI only covers which chairs were tested, so it compares these two trained models, not the architectures
	if ci[0]<=0<=ci[1]: print("no clear difference between these two trained models (CI includes 0)")
	else: print("B is {0} than A by {1:.4f} ({2} the {3} that matters); this compares these two trained models only, not the architectures".format(
		"better" if delta*better>0 else "worse",abs(delta),"above" if abs(delta)>=opt.mde else "below",opt.mde))
elif p<0.05: print("significant at alpha 0.05, B is {0} than A".format("better" if delta*better>0 else "worse"))
elif ci[0]>-opt.mde and ci[1]<opt.mde: print("not significant, and the CI lies inside +/-{0}: no difference that matters".format(opt.mde))
else: print("not significant, but the CI reaches past +/-{0}: inconclusive (more seeds would be needed)".format(opt.mde))
