import numpy as np
import scipy.io
from scipy.spatial import cKDTree
from scipy.ndimage import minimum_filter
import time,os,sys,json,argparse
import util

print(util.toYellow("======================================================="))
print(util.toYellow("evaluate_metrics.py (accuracy/completeness/F-score, no .mat dump)"))
print(util.toYellow("======================================================="))

# own arguments; the rest goes to options.set()
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--testN",type=int,default=0,help="evaluate N evenly spaced test chairs (0 = all)")
parser.add_argument("--note",default="",help="what this run changed (shown in the experiment log)")
parser.add_argument("--pix3d",action="store_true",help="evaluate on real photos (data/pix3d_chair from prepare_pix3d.py) instead of the ShapeNet test set")
parser.add_argument("--pix3dCategory",default="chair",help="with --pix3d: data/pix3d_<this> (prepare_pix3d.py --category); results differ by photo count in their names")
parser.add_argument("--savePred",action="store_true",help="with --pix3d: also save each predicted cloud (up to 20K points) for score_aligned.py")
parser.add_argument("--masks",default="",help="with --pix3d: photos cut out by automatic masks, i.e. data/pix3d_chair/inputRGB128-<rembg model>.npy from prepare_pix3d.py; results are named <load>-<rembg model>")
parser.add_argument("--filter",default="",help="drop floaters before scoring: sor:<std ratio> (statistical outlier removal) views:<allowed violations>[:<depth tolerance>] (multi-view consistency), mesh:<Taubin iterations> (mesh.py surface, 50K points sampled on it) or ml:<t> (mask logit > t instead of > 0); results are named <load>-sor2, <load>-views3t0.04, <load>-ml1 etc.")
parser.add_argument("--inputSet",default="",help="ShapeNet only: inputs from data/<cat>_inputRGB128<this> (wide: render_inputs.py, elevation -5..50); results are named <load>-<this>")
evalOpt,sys.argv[1:] = parser.parse_known_args()

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import data,graph,transform,mesh
import options

opt = options.set(training=False)
opt.batchSize = opt.inputViewN # all 24 views of one chair per batch
TAUS = [0.01,0.02] # F-score thresholds; the object fits in [-0.5,0.5]^3, so 1% and 2% of the box side
LEG_H,LEG_TAU = 0.35,0.02 # "legs": recall within 2% of the GT points in the bottom 35% of the chair's height (y is up)
SAMPLE_N = 20000 # query points per direction; trees keep ALL points (sampling a tree's points biases distances up)
rng = np.random.default_rng(0)
FILTER,*PARAMS = evalOpt.filter.split(":") if evalOpt.filter else [""]
assert (FILTER,len(PARAMS)) in [("",0),("sor",1),("views",1),("views",2),("mesh",1),("ml",1),("unc",1),("jump",1)],"--filter is sor:<ratio>, views:<allowed>[:<tolerance>], mesh:<smoothing iterations>, ml:<mask logit threshold>, unc:<max expected distance> or jump:<share dropped>"
assert FILTER!="unc" or opt.uncHead,"--filter=unc needs a model trained with --uncHead (and --uncHead here)"
PARAMS = [float(p) for p in PARAMS]
assert evalOpt.pix3d or not evalOpt.masks,"--masks is for Pix3D only"
name = opt.load+("-"+FILTER+"t".join("{0:g}".format(p) for p in PARAMS) if FILTER else "")+("-"+evalOpt.masks if evalOpt.masks else "")+("-"+evalOpt.inputSet if evalOpt.inputSet else "")+("-"+opt.category.replace(",","+") if opt.category!="03001627" and not evalOpt.pix3d else "") # what the results are saved as (other ShapeNet categories: <load>-<synset>)

# build graph (same as evaluate.py)
with tf.device("/gpu:0"):
	inputImage = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.inH,opt.inW,opt.inC])
	encoder = graph.encoder if opt.arch=="original" else \
			  graph.encoder_resnet if opt.arch=="resnet" else None
	decoder = graph.decoder if opt.arch=="original" else \
			  graph.decoder_resnet if opt.arch=="resnet" else None
	latent = encoder(opt,inputImage)
	XYZ,maskLogit = decoder(opt,latent) # [B,H,W,3V],[B,H,W,V]
	fuseTrans = tf.nn.l2_normalize(opt.fuseTrans,axis=1)
	XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,fuseTrans) # [B,3,VHW],[B,1,VHW]
	logDist = tf.reshape(tf.transpose(tf.get_collection("logDist")[0],[0,3,1,2]),[opt.batchSize,-1]) if opt.uncHead else tf.zeros([opt.batchSize,1]) # [B,VHW], fuse3D's order
	RtHomView = transform.transParamsToHomMatrix(fuseTrans,np.tile([0,0,-opt.renderDepth],[opt.outViewN,1]).astype(np.float32)) # [V,4,4], as in fuse3D

def sample(V):
	return V[rng.choice(len(V),SAMPLE_N,replace=False)] if len(V)>SAMPLE_N else V

# [accuracy, completeness, F@tau..., legs] for one predicted cloud; distances x100 like evaluate_dist.py
def cloudMetrics(pred,treeGT,VgtQuery):
	if len(pred)==0: return [np.nan,np.nan]+[0.0]*len(TAUS)+[0.0]
	distPred = treeGT.query(sample(pred),workers=-1)[0] # pred->GT
	distGT = cKDTree(pred).query(VgtQuery,workers=-1)[0] # GT->pred
	fscores = []
	for tau in TAUS:
		precision,recall = (distPred<tau).mean(),(distGT<tau).mean()
		fscores.append(2*precision*recall/(precision+recall) if precision+recall>0 else 0.0)
	y = VgtQuery[:,1]; low = y<y.min()+LEG_H*(y.max()-y.min())
	return [distPred.mean()*100,distGT.mean()*100]+fscores+[(distGT[low]<LEG_TAU).mean()]

MESH_N = 50000 # points sampled on the mesh surface (the raw clouds have ~20-35K)
SOR_K,DEPTH_TOL = 16,PARAMS[1] if len(PARAMS)>1 else 0.02 # DEPTH_TOL in object units (the object fits in [-0.5,0.5]^3)
def keepSOR(pts,ratio): # statistical outlier removal: drop points whose mean distance to their 16 nearest neighbours is unusually large
	if len(pts)<=SOR_K: return np.ones(len(pts),bool)
	d = cKDTree(pts).query(pts,k=SOR_K+1,workers=-1)[0][:,1:].mean(axis=1)
	return d<=d.mean()+ratio*d.std()

def keepViews(pts,src,xyz,ml,allowed): # multi-view consistency: a point is in free space for view j if it projects outside j's mask
	# or in front of j's surface; kept if that happens in at most <allowed> of the other views
	# pts [N,3] fused (before the axis swap), src [N] the view each point came from, xyz [H,W,3V] and ml [H,W,V] the raw views
	H,W,V = ml.shape
	# nearest surface within 1 pixel (tolerance at edges), +inf where the 3x3 neighbourhood is all outside the mask
	near = minimum_filter(np.where(ml>0,xyz[...,2*V:],np.inf),size=(3,3,1))
	P = np.concatenate([pts,np.ones([len(pts),1])],axis=1)
	bad = np.zeros(len(pts),int)
	for j in range(V):
		X,Y,Z = (P@toPixel[j].T)[:,:3].T
		u,v = np.round(X).astype(int),np.round(Y).astype(int)
		inImage = (u>=0)&(u<W)&(v>=0)&(v<H)
		seen = inImage&(Z>=near[np.clip(v,0,H-1),np.clip(u,0,W-1),j]-DEPTH_TOL)
		bad += ~seen&(src!=j)
	return bad<=allowed

PIX3D = "data/pix3d_"+evalOpt.pix3dCategory
if evalOpt.pix3d: # one cloud per photo; photos are grouped by CAD model (see prepare_pix3d.py)
	photos = json.load(open(PIX3D+"/info.json"))
	imagesAll = data.loadInput(opt,PIX3D+"/input{1}"+("-"+evalOpt.masks if evalOpt.masks else "")+".npy")
	CADs,viewN = [p["img"] for p in photos],1
else:
	CADs,viewN = data.Loader(opt,loadNovel=False,loadTest=True).CADs,opt.inputViewN
if evalOpt.testN: CADs = CADs[::max(1,len(CADs)//evalOpt.testN)][:evalOpt.testN]
allMetrics = np.zeros([len(CADs),viewN,3+len(TAUS)])
pointN = np.zeros([len(CADs),viewN])
if evalOpt.savePred:
	assert evalOpt.pix3d,"--savePred is for Pix3D only (ShapeNet would be 1356 x 24 clouds)"
	SAVE_N,saveRng = 20000,np.random.default_rng(1) # its own rng, so the metrics are the same with and without saving
	predAll,predN = np.zeros([len(CADs),SAVE_N,3],np.float16),np.zeros(len(CADs),int)

def batches(): # yields 24 input images and [(row,column,GT key)] for the real ones among them
	if evalOpt.pix3d:
		index = { p["img"]:k for k,p in enumerate(photos) }
		rows = [index[c] for c in CADs]
		for s in range(0,len(rows),opt.batchSize):
			idx = rows[s:s+opt.batchSize]
			images = imagesAll[idx+[idx[-1]]*(opt.batchSize-len(idx))] # pad the last batch with copies
			yield images,[(s+a,0,photos[r]["model"]) for a,r in enumerate(idx)]
	else:
		for m,CAD in enumerate(CADs):
			yield data.loadInput(opt,"data/{0}_input{1}"+evalOpt.inputSet+"/"+CAD+".npy"),[(m,a,CAD) for a in range(opt.inputViewN)]

gtCache = {}
def groundTruth(key): # (KD-tree over all GT points, sampled GT query points), kept for the latest key only
	if key not in gtCache:
		if evalOpt.pix3d: Vgt = np.load("{0}/gt/{1}.npy".format(PIX3D,key))
		else:
			gt = scipy.io.loadmat("data/{0}_testGT/{1}.mat".format(opt.category,key))
			Vgt = np.concatenate([gt["V"],gt["Vd"]],axis=0)
		gtCache.clear()
		gtCache[key] = cKDTree(Vgt),sample(Vgt)
	return gtCache[key]

saver = tf.train.Saver()
tfConfig = tf.ConfigProto(allow_soft_placement=True)
tfConfig.gpu_options.allow_growth = True
timeStart = time.time()
with tf.Session(config=tfConfig) as sess:
	util.restoreModel(opt,sess,saver)
	toPixel = opt.Khom2Dto3D@sess.run(RtHomView) # [V,4,4]: fused point -> (X,Y,depth) of each view, the inverse of fuse3D
	print(util.toMagenta("loaded {0}, evaluating {1} {2} x {3} views...".format(opt.load,len(CADs),"Pix3D photos" if evalOpt.pix3d else "chairs",viewN)))
	for b,(images,jobs) in enumerate(batches()):
		xyz,ml,xyzRaw,mlRaw,ld = sess.run([XYZid,ML,XYZ,maskLogit,logDist],feed_dict={ inputImage:images })
		HW,V = opt.outH*opt.outW,opt.outViewN
		src = np.arange(V*HW)//HW # fused points are ordered view by view
		if b==0: # self-check of toPixel: every point projected into its own view lands on the X,Y,depth that view predicted
			for j in range(V):
				back = np.concatenate([xyz[0].T[src==j],np.ones([HW,1])],axis=1)@toPixel[j].T
				assert np.allclose(back[:,:3],xyzRaw[0][...,[j,V+j,2*V+j]].reshape(HW,3),atol=1e-2),"toPixel is not the inverse of fuse3D"
		for a,(m,v,key) in enumerate(jobs):
			treeGT,VgtQuery = groundTruth(key)
			on = ml[a,0]>(PARAMS[0] if FILTER=="ml" else 0) # ml:<t> keeps only points the mask is more confident about
			if FILTER=="jump": on &= transform.keepByDepthJump(xyzRaw[a],mlRaw[a],PARAMS[0]) # jump:<share> drops that share of the points by depth jump
			if FILTER=="unc": on &= ld[a]<np.log(PARAMS[0]) # unc:<d> drops points the head expects farther than d from the surface (object units)
			pred = xyz[a].T[on] # [N,3]
			if FILTER=="sor": pred = pred[keepSOR(pred,PARAMS[0])]
			if FILTER=="views": pred = pred[keepViews(pred,src[on],xyzRaw[a],mlRaw[a],PARAMS[0])]
			if FILTER=="mesh": pred = mesh.samplePoints(*mesh.fromCloud(pred,smooth=int(PARAMS[0])),MESH_N,rng)
			pred = np.stack([pred[:,0],pred[:,2],-pred[:,1]],axis=1) # same axis swap as evaluate_dist.py
			pointN[m,v] = len(pred)
			allMetrics[m,v] = cloudMetrics(pred,treeGT,VgtQuery)
			if evalOpt.savePred:
				keep = pred if len(pred)<=SAVE_N else pred[saveRng.choice(len(pred),SAVE_N,replace=False)]
				predAll[m,:len(keep)],predN[m] = keep,len(keep)
		if (b+1)%50==0 or m+1==len(CADs):
			print("{0}/{1}, accuracy={2:.4f}, completeness={3:.4f}, time={4:.0f}s".format(
				util.toCyan(str(m+1)),len(CADs),*np.nanmean(allMetrics[:m+1],axis=(0,1))[:2],time.time()-timeStart))

# summary row + per-view rows, merged into results_<group>/experiments*.json
def toRow(M,P):
	mean = np.nanmean(M.reshape(-1,M.shape[-1]),axis=0)
	row = { "accuracy":round(float(mean[0]),4),"completeness":round(float(mean[1]),4) }
	for t,tau in enumerate(TAUS): row["fscore_{0}".format(tau)] = round(float(mean[2+t]),4)
	row["legs"] = round(float(mean[2+len(TAUS)]),4)
	row["points"] = round(float(P.mean()),1)
	return row
info = { "model":name,"arch":opt.arch,"data":"pix3d" if evalOpt.pix3d else "shapenet","chairs":len(CADs),"evaluated":time.strftime("%Y-%m-%d %H:%M") }
summary = dict(info,**toRow(allMetrics,pointN),empty=int(np.isnan(allMetrics[:,:,0]).sum()),note=evalOpt.note)
perView = [] if evalOpt.pix3d else [dict(info,view=a,**toRow(allMetrics[:,a],pointN[:,a])) for a in range(opt.inputViewN)] # photos have no fixed views
meta = [{ "label":"evaluate_metrics.py","value":open(__file__).read(),"type":"code","lang":"python" },
		{ "label":"Ground truth","value":PIX3D+"/gt (100K points sampled on each Pix3D CAD model)" if evalOpt.pix3d else "data/{0}_testGT (V+Vd, ~100K points per chair)".format(opt.category) }]
for fname,rows in [("experiments.json",[summary]),("experiments_per_view.json",perView)]:
	path = "results_{0}/{1}".format(opt.group,fname)
	old = json.load(open(path))["rows"] if os.path.exists(path) else []
	old = [r for r in old if (r["model"],r["chairs"])!=(name,len(CADs))] # re-running replaces the row
	util.mkdir(os.path.dirname(path))
	json.dump({ "rows":old+rows,"meta":meta },open(path,"w"),indent=1)
# every cloud's raw values, for compare_runs.py (bootstrap over chairs)
np.savez("results_{0}/metrics_{1}_{2}.npz".format(opt.group,name,len(CADs)),
		 allMetrics=allMetrics,pointN=pointN,CADs=np.array(CADs),taus=np.array(TAUS))
if evalOpt.savePred: # clouds in the GT frame, for score_aligned.py
	np.savez("results_{0}/pred_{1}_{2}.npz".format(opt.group,name,len(CADs)),points=predAll,count=predN,img=np.array(CADs),frame="gt")
print(util.toGreen(json.dumps(summary)))
