# score saved Pix3D point clouds like evaluate_metrics.py, after bringing them into the GT frame
#   frame "gt" (ours, evaluate_metrics.py --pix3d --savePred): already there, our model predicts the chair's canonical pose itself
#   frame "camera" (TripoSR, eval_triposr.py): rotated with the photo's annotated pose (Pix3D rot_mat) into the model frame;
#     the fixed axis change between TripoSR's and Pix3D's camera conventions is found by search (printed, as a self-check)
# modes: raw  as predicted (frame "gt" only)
#        norm bbox centred with diagonal 1, like the GT (one photo cannot pin down scale and distance)
#        icp  norm + rigid ICP onto the GT: forgives small pose errors (ICP only finds the nearest fit)
#        free norm + ICP from 36 starting rotations, the best kept: shape only, any pose error forgiven
# writes results_p1/metrics_<name>-<mode>_<N>.npz in evaluate_metrics.py's format, for compare_runs.py --chairs=<N>
# usage: python -I score_aligned.py data/pix3d_download results_p1/pred_<name>_<N>.npz
import numpy as np,json,os,sys,itertools
from multiprocessing import Pool
from scipy.spatial import cKDTree
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import prepare_pix3d as P

TAUS,SAMPLE_N = [0.01,0.02],20000 # as in evaluate_metrics.py
CONVENTION = None # (M,transpose) for frame "camera", from findConvention()

def load(src,path): # sets the globals the pool workers read (they are forked, so they inherit them)
	global d,points,count,imgs,frame,name,N,gtKey,pose,MODES
	d = np.load(path)
	points,count,imgs,frame = d["points"],d["count"],list(d["img"]),str(d["frame"])
	name,N = os.path.basename(path)[len("pred_"):-len(".npz")].rsplit("_",1)
	gtKey = { p["img"]:p["model"] for c in ("chair","sofa","table","wardrobe") if os.path.exists("data/pix3d_{0}/info.json".format(c)) # img/<category>/...
			  for p in json.load(open("data/pix3d_{0}/info.json".format(c))) }
	pose = { e["img"]:np.array(e["rot_mat"]) for e in json.load(open(os.path.join(src,"pix3d.json"))) }
	MODES = ["raw","norm","icp","free"] if frame=="gt" else ["norm","icp","free"]

# candidate camera conventions: TripoSR axes -> Pix3D camera axes (signed permutations), with rot_mat or its transpose
SIGNED = [np.eye(3)[list(p)]*s for p in itertools.permutations(range(3)) for s in itertools.product([1,-1],repeat=3)]
CANDIDATES = [(M,t) for M in SIGNED for t in (False,True)]

def metrics(pred,Vgt,tree,rng,n=SAMPLE_N): # = evaluate_metrics.cloudMetrics (n smaller for the convention search)
	if len(pred)==0: return [np.nan,np.nan]+[0.0]*len(TAUS)+[0.0]
	sample = lambda V: V[rng.choice(len(V),n,replace=False)] if len(V)>n else V
	distPred = tree.query(sample(pred))[0] # pred->GT
	G = sample(Vgt); distGT = cKDTree(pred).query(G)[0] # GT->pred
	fscores = []
	for tau in TAUS:
		precision,recall = (distPred<tau).mean(),(distGT<tau).mean()
		fscores.append(2*precision*recall/(precision+recall) if precision+recall>0 else 0.0)
	y = G[:,1]; low = y<y.min()+0.35*(y.max()-y.min()) # legs, as in evaluate_metrics.py
	return [distPred.mean()*100,distGT.mean()*100]+fscores+[(distGT[low]<0.02).mean()]

def icp(pred,Vgt,tree,rng,iters=30,n=5000): # rigid point-to-point; pairs beyond the 90th percentile distance are ignored (floaters)
	S = pred[rng.choice(len(pred),min(n,len(pred)),replace=False)]
	R,t = np.eye(3),np.zeros(3)
	for _ in range(iters):
		Q = S@R.T+t
		dist,j = tree.query(Q)
		keep = dist<=np.percentile(dist,90)
		A,B = Q[keep],Vgt[j[keep]]
		U,_,Vt = np.linalg.svd((A-A.mean(0)).T@(B-B.mean(0))) # Kabsch
		dR = Vt.T@np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))])@U.T
		R,t = dR@R,dR@(t-A.mean(0))+B.mean(0)
	return pred@R.T+t

def rotY(a): c,s = np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotX(a): c,s = np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
STARTS = [rotY(y)@rotX(p) for y in np.radians(range(0,360,30)) for p in np.radians([-30,0,30])] # 12 headings x 3 tilts

def poseFree(pred,Vgt,tree,rng): # any pose error forgiven: short ICP from every start onto 2K GT points (far-off starts make
	G = Vgt[rng.choice(len(Vgt),2000,replace=False)]; treeG = cKDTree(G) # queries on the full GT slow), best by two-way distance, refined on all
	def twoWay(Q): Q = Q[rng.choice(len(Q),min(2000,len(Q)),replace=False)]; return treeG.query(Q)[0].mean()+cKDTree(Q).query(G)[0].mean()
	# re-normalized after rotating: the GT is normalized upright, and a tilted cloud's bbox gives the wrong scale
	best = min((icp(P.normalize(pred@R.T),G,treeG,rng,iters=10,n=1000) for R in STARTS),key=twoWay)
	return icp(P.normalize(best),Vgt,tree,rng)

def toGT(k,M,transpose): # TripoSR frame -> camera (M) -> Pix3D model frame (rot_mat maps model -> camera) -> GT frame
	R = pose[imgs[k]]
	return points[k,:count[k]].astype(np.float64)@(P.TO_GT@(R if transpose else R.T)@M).T

def loadGT(k):
	Vgt = np.load("data/pix3d_{0}/gt/{1}.npy".format(imgs[k].split("/")[1],gtKey[imgs[k]])).astype(np.float64)
	return Vgt,cKDTree(Vgt)

def searchPhoto(k): # F@2% of every candidate convention on photo k (norm mode, smaller samples)
	Vgt,tree = loadGT(k); rng = np.random.default_rng(k)
	return [metrics(P.normalize(toGT(k,M,t)),Vgt,tree,rng,n=3000)[3] if count[k] else 0.0 for M,t in CANDIDATES]

def aligned(k): # photo k's cloud in each mode ({} if empty), its GT, and the rng the metrics continue with (seeded per photo)
	Vgt,tree = loadGT(k); rng = np.random.default_rng(k)
	if count[k]==0: return {},Vgt,tree,rng
	pred = points[k,:count[k]].astype(np.float64) if frame=="gt" else toGT(k,*CONVENTION)
	out = { "raw":pred,"norm":P.normalize(pred) }
	out["icp"] = icp(out["norm"],Vgt,tree,rng)
	out["free"] = poseFree(out["norm"],Vgt,tree,np.random.default_rng([k,1])) # own rng: the other modes' numbers stay as they were
	return out,Vgt,tree,rng

def scorePhoto(k):
	out,Vgt,tree,rng = aligned(k)
	return [metrics(out.get(m,np.zeros([0,3])),Vgt,tree,rng) for m in MODES]

def findConvention(): # one convention for all photos, chosen on 100 evenly spaced ones; the runner-up should be far behind
	with Pool(12) as pool: F = np.array(pool.map(searchPhoto,list(range(0,len(imgs),max(1,len(imgs)//100)))[:100])).mean(0)
	order = np.argsort(-F)
	for i in order[:3]: print("convention",CANDIDATES[i][0].astype(int).tolist(),"rot_mat"+("" if CANDIDATES[i][1] else ".T"),"F@2% {0:.3f}".format(F[i]))
	return CANDIDATES[order[0]]

if __name__=="__main__":
	load(*sys.argv[1:3])
	if frame=="camera": CONVENTION = findConvention()
	with Pool(12) as pool: # forked after CONVENTION is set, so the workers see it
		M = np.array(pool.map(scorePhoto,range(len(imgs)),chunksize=8)) # [N,modes,5]
	for i,mode in enumerate(MODES):
		np.savez("results_p1/metrics_{0}-{1}_{2}.npz".format(name,mode,N),allMetrics=M[:,i:i+1],pointN=count[:,None],CADs=np.array(imgs),taus=np.array(TAUS))
		mean = np.nanmean(M[:,i],axis=0)
		print("{0}-{1}: accuracy {2:.4f}, completeness {3:.4f}, F@1% {4:.4f}, F@2% {5:.4f}, legs {6:.4f} ({7} photos, {8} empty)".format(name,mode,*mean,len(imgs),(count==0).sum()))
	if "seconds" in d: print("seconds per photo: {0:.3f} image -> triplane, {1:.3f} triplane -> mesh; peak GPU memory {2:.0f} MB".format(*d["seconds"].mean(0),float(d["peakMB"])))
