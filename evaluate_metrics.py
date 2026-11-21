import numpy as np
import scipy.io
from scipy.spatial import cKDTree
import time,os,sys,json,argparse
import util

print(util.toYellow("======================================================="))
print(util.toYellow("evaluate_metrics.py (accuracy/completeness/F-score, no .mat dump)"))
print(util.toYellow("======================================================="))

# own arguments; the rest goes to options.set()
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--testN",type=int,default=0,help="evaluate N evenly spaced test chairs (0 = all)")
parser.add_argument("--note",default="",help="what this run changed (shown in the experiment log)")
evalOpt,sys.argv[1:] = parser.parse_known_args()

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import data,graph,transform
import options

opt = options.set(training=False)
opt.batchSize = opt.inputViewN # all 24 views of one chair per batch
TAUS = [0.01,0.02] # F-score thresholds; the object fits in [-0.5,0.5]^3, so 1% and 2% of the box side
SAMPLE_N = 20000 # query points per direction; trees keep ALL points (sampling a tree's points biases distances up)
rng = np.random.default_rng(0)

# build graph (same as evaluate.py)
with tf.device("/gpu:0"):
	inputImage = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.inH,opt.inW,3])
	encoder = graph.encoder if opt.arch=="original" else \
			  graph.encoder_resnet if opt.arch=="resnet" else None
	decoder = graph.decoder if opt.arch=="original" else \
			  graph.decoder_resnet if opt.arch=="resnet" else None
	latent = encoder(opt,inputImage)
	XYZ,maskLogit = decoder(opt,latent) # [B,H,W,3V],[B,H,W,V]
	fuseTrans = tf.nn.l2_normalize(opt.fuseTrans,axis=1)
	XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,fuseTrans) # [B,3,VHW],[B,1,VHW]

def sample(V):
	return V[rng.choice(len(V),SAMPLE_N,replace=False)] if len(V)>SAMPLE_N else V

# [accuracy, completeness, F@tau...] for one predicted cloud; distances x100 like evaluate_dist.py
def cloudMetrics(pred,treeGT,VgtQuery):
	if len(pred)==0: return [np.nan,np.nan]+[0.0]*len(TAUS)
	distPred = treeGT.query(sample(pred),workers=-1)[0] # pred->GT
	distGT = cKDTree(pred).query(VgtQuery,workers=-1)[0] # GT->pred
	fscores = []
	for tau in TAUS:
		precision,recall = (distPred<tau).mean(),(distGT<tau).mean()
		fscores.append(2*precision*recall/(precision+recall) if precision+recall>0 else 0.0)
	return [distPred.mean()*100,distGT.mean()*100]+fscores

CADs = data.Loader(opt,loadNovel=False,loadTest=True).CADs
if evalOpt.testN: CADs = CADs[::max(1,len(CADs)//evalOpt.testN)][:evalOpt.testN]
allMetrics = np.zeros([len(CADs),opt.inputViewN,2+len(TAUS)])
pointN = np.zeros([len(CADs),opt.inputViewN])

saver = tf.train.Saver()
tfConfig = tf.ConfigProto(allow_soft_placement=True)
tfConfig.gpu_options.allow_growth = True
timeStart = time.time()
with tf.Session(config=tfConfig) as sess:
	util.restoreModel(opt,sess,saver)
	print(util.toMagenta("loaded {0}, evaluating {1} chairs x {2} views...".format(opt.load,len(CADs),opt.inputViewN)))
	for m,CAD in enumerate(CADs):
		images = np.load("data/{0}_inputRGB/{1}.npy".format(opt.category,CAD))/255.0
		xyz,ml = sess.run([XYZid,ML],feed_dict={ inputImage:images })
		gt = scipy.io.loadmat("data/{0}_testGT/{1}.mat".format(opt.category,CAD))
		Vgt = np.concatenate([gt["V"],gt["Vd"]],axis=0)
		treeGT,VgtQuery = cKDTree(Vgt),sample(Vgt)
		for a in range(opt.inputViewN):
			pred = xyz[a].T[ml[a,0]>0] # [N,3]
			pred = np.stack([pred[:,0],pred[:,2],-pred[:,1]],axis=1) # same axis swap as evaluate_dist.py
			pointN[m,a] = len(pred)
			allMetrics[m,a] = cloudMetrics(pred,treeGT,VgtQuery)
		if (m+1)%50==0 or m+1==len(CADs):
			print("{0}/{1} chairs, accuracy={2:.4f}, completeness={3:.4f}, time={4:.0f}s".format(
				util.toCyan(str(m+1)),len(CADs),*np.nanmean(allMetrics[:m+1],axis=(0,1))[:2],time.time()-timeStart))

# summary row + per-view rows, merged into results_<group>/experiments*.json
def toRow(M,P):
	mean = np.nanmean(M.reshape(-1,M.shape[-1]),axis=0)
	row = { "accuracy":round(float(mean[0]),4),"completeness":round(float(mean[1]),4) }
	for t,tau in enumerate(TAUS): row["fscore_{0}".format(tau)] = round(float(mean[2+t]),4)
	row["points"] = round(float(P.mean()),1)
	return row
info = { "model":opt.load,"arch":opt.arch,"chairs":len(CADs),"evaluated":time.strftime("%Y-%m-%d %H:%M") }
summary = dict(info,**toRow(allMetrics,pointN),empty=int(np.isnan(allMetrics[:,:,0]).sum()),note=evalOpt.note)
perView = [dict(info,view=a,**toRow(allMetrics[:,a],pointN[:,a])) for a in range(opt.inputViewN)]
meta = [{ "label":"evaluate_metrics.py","value":open(__file__).read(),"type":"code","lang":"python" },
		{ "label":"Ground truth","value":"data/{0}_testGT (V+Vd, ~100K points per chair)".format(opt.category) }]
for fname,rows in [("experiments.json",[summary]),("experiments_per_view.json",perView)]:
	path = "results_{0}/{1}".format(opt.group,fname)
	old = json.load(open(path))["rows"] if os.path.exists(path) else []
	old = [r for r in old if (r["model"],r["chairs"])!=(opt.load,len(CADs))] # re-running replaces the row
	util.mkdir(os.path.dirname(path))
	json.dump({ "rows":old+rows,"meta":meta },open(path,"w"),indent=1)
# every cloud's raw values, for compare_runs.py (bootstrap over chairs)
np.savez("results_{0}/metrics_{1}_{2}.npz".format(opt.group,opt.load,len(CADs)),
		 allMetrics=allMetrics,pointN=pointN,CADs=np.array(CADs),taus=np.array(TAUS))
print(util.toGreen(json.dumps(summary)))
