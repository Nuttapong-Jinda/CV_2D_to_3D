# ShapeNetCore v2 mesh -> the paper's depth renders without Blender (render/render.py, render_fixed.py, convertEXR.py):
# orthographic camera (ortho_scale 1, 128 px) on the unit sphere looking at the origin; 100 random views (render/util.randomRotation
# with a random roll) and the 8 fixed cube-corner views; Z = depth along the view axis, 0 = background
# the camera maths is render/util.py itself (imported with a stub bpy). The mesh is placed as the Blender script did:
# OBJ import (Y up -> Blender Z up), then the v2 fix of -90 degrees about z, i.e. blender (x,y,z) = (-z,-x,y) of the OBJ
# meshes are read straight from the ShapeNet zip (nothing extracted); a z-buffer rasterizer (numba) samples pixel centres
# writes data/<cat>_depth/<CAD>.mat {Z [100,128,128], trans [100,4]} and data/<cat>_depth_fixed8/<CAD>.mat {Z [8,128,128]}
#   (float32, compressed; the chair files from the authors are float64, uncompressed: data.py reads both)
# usage: python render_depth.py <cat>.zip [--check | --testGT]   (category = the zip's name; models = data/<cat>_{train,test}.list)
#   --testGT: data/<cat>_testGT/<CAD>.mat {V: mesh vertices, Vd: 100K points uniform on the surface} for the test models, in the
#     frame of the authors' chair test GT, (-z,y,x) of the centred OBJ (theirs: Vd from densify/ edge splitting instead)
#   --check: re-render 30 chairs with the quaternions stored in the authors' data/03001627_depth and compare (mask IoU, depth error)
import numpy as np,os,sys,types,zipfile,zlib,scipy.io
from multiprocessing import Pool
import numba
sys.modules.setdefault("bpy",types.ModuleType("bpy")) # render/util.py imports bpy only for its Blender-side helpers
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"render"))
import util as R
import mesh as M

RES,N,FIXED = 128,100,8
ZIP = sys.argv[1]
CAT = os.path.basename(ZIP).split(".")[0]

def loadOBJ(text): # vertices and triangles (polygons fanned); shortcut: negative (relative) indices assume they refer to the end of the file, none seen in ShapeNet
	V,F = [],[]
	for line in text.splitlines():
		if line.startswith("v "): V.append(line.split()[1:4])
		elif line.startswith("f "):
			idx = [int(s.split("/")[0]) for s in line.split()[1:]]
			F += [(idx[0],idx[k],idx[k+1]) for k in range(1,len(idx)-1)]
	V,F = np.array(V,float),np.array(F,np.int64).reshape(-1,3)
	return V,np.where(F>0,F-1,F+len(V))

def toBlender(V): return np.stack([-V[:,2],-V[:,0],V[:,1]],axis=1)

@numba.njit(cache=True)
def raster(P,F,H,W): # P [n,3]: pixel x, pixel y, depth; nearest depth at each pixel centre, inf = empty
	Z = np.full((H,W),np.inf)
	for t in range(F.shape[0]):
		a,b,c = P[F[t,0]],P[F[t,1]],P[F[t,2]]
		area = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
		if abs(area)<1e-12: continue
		x0 = max(int(np.ceil(min(a[0],b[0],c[0])-0.5)),0); x1 = min(int(np.floor(max(a[0],b[0],c[0])-0.5)),W-1)
		y0 = max(int(np.ceil(min(a[1],b[1],c[1])-0.5)),0); y1 = min(int(np.floor(max(a[1],b[1],c[1])-0.5)),H-1)
		for py in range(y0,y1+1):
			for px in range(x0,x1+1):
				x,y = px+0.5,py+0.5
				w0 = ((b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x))/area
				w1 = ((c[0]-x)*(a[1]-y)-(c[1]-y)*(a[0]-x))/area
				w2 = 1-w0-w1
				if w0>=0 and w1>=0 and w2>=0:
					z = w0*a[2]+w1*b[2]+w2*c[2]
					if z<Z[py,px]: Z[py,px] = z
	return Z

def render(V,F,q): # V in Blender world; q = world -> Blender camera (the stored trans); camera at distance 1 on its +z axis
	cam = V@R.quaternionToRotMatrix(q).T+[0,0,-1]
	Z = raster(np.stack([RES*cam[:,0]+RES/2,RES/2-RES*cam[:,1],-cam[:,2]],axis=1),F,RES,RES)
	Z[np.isinf(Z)] = 0
	return Z

def camera(camPos,theta): # = render.py: the stored quaternion of a camera at camPos with roll theta (degrees)
	q = R.quaternionProduct(R.camRotQuaternion(camPos,theta),R.camPosToQuaternion(camPos))
	return np.array(R.cameraExtrinsicMatrix(q,camPos)[0])

def fixedViews(): return np.array([camera(p,0) for p in R.getFixedViews(FIXED)])

def mesh(z,CAD): # centred on its bounding box like the authors' renders (v2's model_normalized is off by up to 0.16; the scale, diagonal 1, matches)
	V,F = loadOBJ(z.read("{0}/{1}/models/model_normalized.obj".format(CAT,CAD)).decode("utf-8","ignore"))
	return V-(V.max(0)+V.min(0))/2,F

def renderModel(CAD): # None if done, else what went wrong
	out = "data/{0}_depth/{1}.mat".format(CAT,CAD)
	if os.path.exists(out): return None
	try:
		with zipfile.ZipFile(ZIP) as z: V,F = mesh(z,CAD)
	except KeyError: return "not in the zip: "+CAD
	V = toBlender(V)
	np.random.seed(zlib.crc32(CAD.encode())) # randomRotation uses the global RNG; per model, so reruns give the same views
	trans = []
	for _ in range(N):
		rho,azim,elev,theta = R.randomRotation()
		trans.append(camera(R.objectCenteredCamPos(rho,azim,elev),theta))
	trans = np.array(trans)
	Z = np.stack([render(V,F,q) for q in trans]).astype(np.float32)
	Zf = np.stack([render(V,F,q) for q in fixedViews()]).astype(np.float32)
	if (Z>0).mean()<1e-3: return "empty render: "+CAD
	scipy.io.savemat("data/{0}_depth_fixed{1}/{2}.mat".format(CAT,FIXED,CAD),{"Z":Zf},do_compression=True)
	scipy.io.savemat(out,{"Z":Z,"trans":trans},do_compression=True) # last: its existence marks the model done
	return None

def testGT(CAD):
	out = "data/{0}_testGT/{1}.mat".format(CAT,CAD)
	if os.path.exists(out): return None
	try:
		with zipfile.ZipFile(ZIP) as z: V,F = mesh(z,CAD)
	except KeyError: return "not in the zip: "+CAD
	P = M.samplePoints(V,F,100000,np.random.default_rng(zlib.crc32(CAD.encode())))
	T = lambda X: np.stack([-X[:,2],X[:,1],X[:,0]],axis=1)
	scipy.io.savemat(out,{"V":T(V),"Vd":T(P)},do_compression=True)
	return None

def check():
	assert np.allclose(np.abs((fixedViews()*np.load("data/trans_fuse8.npy")).sum(1)),1,atol=1e-5),"fixed views differ from data/trans_fuse8.npy"
	print("fixed views = data/trans_fuse8.npy")
	CADs = sorted(f[:-4] for f in os.listdir("data/03001627_depth"))[::200][:30]
	ious,errs = [],[]
	with zipfile.ZipFile(ZIP) as z:
		for CAD in CADs:
			ref = scipy.io.loadmat("data/03001627_depth/{0}.mat".format(CAD))
			V,F = mesh(z,CAD); V = toBlender(V)
			for Zr,q in list(zip(ref["Z"],ref["trans"]))[:10]:
				Z = render(V,F,q); a,b = Z>0,Zr>0
				ious.append((a&b).sum()/max((a|b).sum(),1)); errs.append(np.abs(Z-Zr)[a&b].mean() if (a&b).any() else np.nan)
	print("{0} chairs x 10 views vs the authors' depth: mask IoU median {1:.3f} (min {2:.3f}), depth error median {3:.4f} (object units)".format(
		len(CADs),np.median(ious),np.min(ious),np.nanmedian(errs)))
	return np.median(ious),np.nanmedian(errs)

if __name__=="__main__":
	if "--check" in sys.argv: check(); sys.exit()
	if "--testGT" in sys.argv:
		os.makedirs("data/{0}_testGT".format(CAT),exist_ok=True)
		CADs = sorted(l.strip().split("/")[1] for l in open("data/{0}_test.list".format(CAT)))
		with Pool(12) as pool: problems = [p for p in pool.imap_unordered(testGT,CADs,chunksize=4) if p]
		print("{0}: {1} test models, {2} problems".format(CAT,len(CADs),len(problems)),*problems[:20],sep=chr(10)); sys.exit()
	CADs = sorted({l.strip().split("/")[1] for s in ("train","test") for l in open("data/{0}_{1}.list".format(CAT,s))})
	for d in ("depth","depth_fixed{0}".format(FIXED)): os.makedirs("data/{0}_{1}".format(CAT,d),exist_ok=True)
	with Pool(12) as pool: problems = [p for p in pool.imap_unordered(renderModel,CADs,chunksize=4) if p]
	print("{0}: {1} models, {2} problems".format(CAT,len(CADs),len(problems)),*problems[:20],sep="\n")
