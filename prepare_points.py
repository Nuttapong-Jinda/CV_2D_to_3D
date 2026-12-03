# GT surface points for the Chamfer loss (train.py --lambdaCD): each chair's 100 GT depth maps back-projected to 3D
# (inverse of transform.render2D: orthographic Khom3Dto2D, camera [R(q)|(0,0,-renderDepth)]), thinned to even density
# writes data/<category>_points/<CAD>.npy [N,3] for the train chairs
# usage: python prepare_points.py --check   (test chairs vs the mesh-sampled GT in data/<category>_testGT, and view coverage)
#        python prepare_points.py           (all train chairs)
#   [--category=<synset id>] for the other categories (default 03001627, chairs)
import numpy as np,scipy.io,os,sys,zlib
from multiprocessing import Pool
from scipy.spatial import cKDTree

N,VOXEL,RENDER_DEPTH = 8192,0.006,1.0
CAT = next((a.split("=")[1] for a in sys.argv if a.startswith("--category=")),"03001627")
OFFSET = 0.5 # pixel centre; --check: F@1% vs the test GT 0.901 / 0.910 / 0.917 for offsets 0 / 0.4 / 0.5

def quatToR(q): # = transform.quaternionToRotMatrix
	a,b,c,d = q/np.linalg.norm(q)
	return np.array([[1-2*(c*c+d*d),2*(b*c-a*d),2*(a*c+b*d)],
					 [2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b)],
					 [2*(b*d-a*c),2*(a*b+c*d),1-2*(b*b+c*c)]])

def backProject(Z,trans,offset=OFFSET):
	H,W = Z.shape[1:]
	v,u = np.mgrid[0:H,0:W]+offset
	pts = []
	for z,q in zip(Z,trans):
		m = z!=0
		cam = np.stack([(u[m]-W/2)/W,(H/2-v[m])/H,-z[m]],axis=1) # inverse of Khom3Dto2D
		pts.append((cam+[0,0,RENDER_DEPTH])@quatToR(q)) # p = R^T (cam - t)
	return np.concatenate(pts)

def thin(P,rng): # one point per VOXEL cell (views overlap, so raw density is uneven), then N of them
	k = np.floor(P/VOXEL).astype(np.int64)+1024
	_,first = np.unique((k[:,0]<<22)|(k[:,1]<<11)|k[:,2],return_index=True)
	P = P[first]
	return P[rng.choice(len(P),N,replace=len(P)<N)].astype(np.float32)

def load(CAD):
	raw = scipy.io.loadmat("data/{0}_depth/{1}.mat".format(CAT,CAD))
	return raw["Z"],raw["trans"]

def build(CAD):
	out = "data/{0}_points/{1}.npy".format(CAT,CAD)
	if not os.path.exists(out): np.save(out,thin(backProject(*load(CAD)),np.random.default_rng(zlib.crc32(CAD.encode()))))

def listCADs(split):
	with open("data/{0}_{1}.list".format(CAT,split)) as f: return sorted(l.strip().split("/")[1] for l in f)

def check():
	rng = np.random.default_rng(0)
	CADs = listCADs("test")[::68][:20]
	for offset in [0,0.4,0.5]:
		scores = []
		for CAD in CADs:
			gt = scipy.io.loadmat("data/{0}_testGT/{1}.mat".format(CAT,CAD))
			G = np.concatenate([gt["V"],gt["Vd"]])
			P = thin(backProject(*load(CAD),offset),rng)
			P = np.stack([P[:,0],P[:,2],-P[:,1]],axis=1) # the test GT's axes, as in evaluate_metrics.py
			dP,dG = cKDTree(G).query(P)[0],cKDTree(P).query(G[rng.choice(len(G),20000)])[0]
			pr,re = (dP<0.01).mean(),(dG<0.01).mean()
			scores.append([dP.mean()*100,dG.mean()*100,2*pr*re/(pr+re)])
		print("offset {0}: accuracy {1:.3f} completeness {2:.3f} F@1% {3:.3f} (20 test chairs)".format(offset,*np.mean(scores,0)))
	Z,trans = load(CADs[0])
	print("depth maps",Z.shape)
	cams = np.array([quatToR(q).T@[0,0,RENDER_DEPTH] for q in trans]) # camera centres = -R^T t
	print("cameras below the object, for each axis taken as up:",[(cams[:,i]<0).sum() for i in range(3)],"of",len(cams))

if __name__=="__main__":
	if "--check" in sys.argv: check()
	else:
		os.makedirs("data/{0}_points".format(CAT),exist_ok=True)
		CADs = listCADs("train")
		with Pool(6) as pool: pool.map(build,CADs,chunksize=16)
		assert all(np.load("data/{0}_points/{1}.npy".format(CAT,c)).shape==(N,3) for c in CADs[::500])
		print("saved",len(CADs),"point clouds to data/{0}_points".format(CAT))
