# how well does each model get the chair's proportions? width / height / depth of the predicted cloud vs the GT, per photo
# a single photo cannot give real size (a small chair near the camera looks like a big one far away), so only scale-free
# numbers are compared: height/width and depth/width. If the user gives one real dimension, the others are off by these ratios.
# the cloud is taken exactly as score_aligned.py scores it, in two of its modes:
#   free  pose-free ICP fit onto the GT (the main score's mode: shape only)
#   norm  as predicted, no fitting (ours: the model's own canonical pose; TripoSR: rotated with the annotated photo pose)
# extents are the 2nd-98th percentile span per GT axis (x = front-back depth, y = height, z = width), the same for pred and
# GT, so a few stray points do not set the size
# writes results_p1/dims_<name>_<N>.npz: dims [N,2 modes,2 (pred,gt),3 (depth,height,width)], NaN for empty clouds
# usage: python -I measure_dims.py data/pix3d_download results_p1/pred_<name>_<N>.npz
import numpy as np,os,sys
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import score_aligned as S

MODES = ["free","norm"]

def extent(V): lo,hi = np.percentile(V,[2,98],axis=0); return hi-lo

def photoDims(k):
	out,Vgt,_,_ = S.aligned(k)
	g = extent(Vgt)
	return [[extent(out[m]) if m in out else np.full(3,np.nan),g] for m in MODES]

def ratios(D): return np.stack([D[...,1]/D[...,2],D[...,0]/D[...,2]],axis=-1) # height/width, depth/width

if __name__=="__main__":
	S.load(*sys.argv[1:3])
	if S.frame=="camera": S.CONVENTION = S.findConvention()
	V = np.random.default_rng(0).random([5000,3])*[1,2,3] # self-check: a box 1 x 2 x 3 measures as such (to the percentile cut)
	assert np.allclose(extent(V),[0.96,1.92,2.88],atol=0.03),extent(V)
	with Pool(12) as pool: D = np.array(pool.map(photoDims,range(len(S.imgs)),chunksize=8)) # [N,modes,2,3]
	np.savez("results_p1/dims_{0}_{1}.npz".format(S.name,S.N),dims=D,img=np.array(S.imgs),modes=np.array(MODES))
	for i,m in enumerate(MODES):
		R = ratios(D[:,i]); err = np.abs(R[:,0]/R[:,1]-1)*100 # [N,2] % error of height/width and depth/width
		print("{0}-{1}: median error height/width {2:.1f}%, depth/width {3:.1f}%; within 10%: {4:.0f}% / {5:.0f}% of photos".format(
			S.name,m,*np.nanmedian(err,0),*(np.nanmean(err<10,0)*100)))
