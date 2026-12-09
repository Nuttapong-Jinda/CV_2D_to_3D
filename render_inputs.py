# ShapeNetCore v2 mesh -> wide-angle encoder inputs. The R2N2 renders (prepare_r2n2.py) only look down from 25-30 deg, while Pix3D
# photos are mostly taken from 0-20 deg, and the 4-category model scores 0.05-0.07 lower there (P20 elevation diagnostic).
# 24 views per model: elevation U(-5,50) deg, azimuth U(0,360), no roll, perspective FoV U(10,50) deg, the whole object in frame;
# flat two-sided Lambert shading of the .mtl colours under a random light (texture maps count as their mean colour;
# shortcut: no UV texturing, add it if the untextured look turns out to matter); rendered at 384 px, then cut out and cropped like
# the photos and the R2N2 renders (prepare_pix3d.cropPhoto, CROP[128]). Same mesh placement and cameras as render_depth.py.
# writes data/<cat>_inputRGB128wide/<CAD>.npy [24,128,128,3] uint8 (prepare_r2n2.py's format) and <CAD>.cam.npy [24,3] (elevation, azimuth, FoV)
# usage (~/pcg: numba): python render_inputs.py <cat>.zip [--test]   (--test: test models only; models = data/<cat>_{train,test}.list)
import numpy as np,os,sys,io,posixpath,zipfile,zlib
from multiprocessing import Pool
from PIL import Image
import numba
import render_depth as RD # reads the zip from sys.argv[1] too
import prepare_pix3d as P

RES,VIEWS,GRAY = 384,24,np.array([0.7,0.7,0.7])
out = "data/{0}_inputRGB128wide".format(RD.CAT)

def loadMesh(z,CAD): # V [n,3] centred as render_depth.mesh, F [m,3], colour per face [m,3] in [0,1], textured face [m] bool
	base = "{0}/{1}/models/".format(RD.CAT,CAD)
	kd,tex,cur = {},set(),None
	try: mtl = z.read(base+"model_normalized.mtl").decode("utf-8","ignore")
	except KeyError: mtl = ""
	for line in mtl.splitlines():
		s = line.split()
		if not s: continue
		if s[0]=="newmtl": cur = " ".join(s[1:]); kd[cur] = GRAY
		elif s[0]=="Kd" and cur is not None: kd[cur] = np.clip(np.array(s[1:4],float),0,1)
		elif s[0]=="map_Kd" and cur is not None:
			try: kd[cur] = np.asarray(Image.open(io.BytesIO(z.read(posixpath.normpath(base+" ".join(s[1:]))))).convert("RGB").resize((16,16)),float).reshape(-1,3).mean(0)/255; tex.add(cur)
			except (KeyError,OSError): pass
	V,F,C,T,col,t = [],[],[],[],GRAY,False
	for line in z.read(base+"model_normalized.obj").decode("utf-8","ignore").splitlines():
		if line.startswith("v "): V.append(line.split()[1:4])
		elif line.startswith("usemtl"): name = line[6:].strip(); col,t = kd.get(name,GRAY),name in tex
		elif line.startswith("f "):
			idx = [int(s.split("/")[0]) for s in line.split()[1:]]
			for k in range(1,len(idx)-1): F.append((idx[0],idx[k],idx[k+1])); C.append(col); T.append(t)
	V,F = np.array(V,float),np.array(F,np.int64).reshape(-1,3)
	return V-(V.max(0)+V.min(0))/2,np.where(F>0,F-1,F+len(V)),np.array(C).reshape(-1,3),np.array(T,bool)

@numba.njit(cache=True)
def rasterId(P,F,H,W,plain): # = render_depth.raster, plus the nearest face at each pixel (-1 = empty); P[:,2] smaller = nearer
	# textured ShapeNet models hold every face twice, one copy in a plain colour (white/black) and facing either way: at equal depth
	# the textured copy wins (plain [m]: 1 = untextured), then the one facing the camera; else the copies speckle
	Z = np.full((H,W),np.inf); I = np.full((H,W),-1,np.int64)
	for t in range(F.shape[0]):
		a,b,c = P[F[t,0]],P[F[t,1]],P[F[t,2]]
		area = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
		if abs(area)<1e-12: continue
		bias = 2e-9*plain[t]+(1e-9 if area>0 else 0.0)
		x0 = max(int(np.ceil(min(a[0],b[0],c[0])-0.5)),0); x1 = min(int(np.floor(max(a[0],b[0],c[0])-0.5)),W-1)
		y0 = max(int(np.ceil(min(a[1],b[1],c[1])-0.5)),0); y1 = min(int(np.floor(max(a[1],b[1],c[1])-0.5)),H-1)
		for py in range(y0,y1+1):
			for px in range(x0,x1+1):
				x,y = px+0.5,py+0.5
				w0 = ((b[0]-x)*(c[1]-y)-(b[1]-y)*(c[0]-x))/area
				w1 = ((c[0]-x)*(a[1]-y)-(c[1]-y)*(a[0]-x))/area
				w2 = 1-w0-w1
				if w0>=0 and w1>=0 and w2>=0:
					z = w0*a[2]+w1*b[2]+w2*c[2]+bias
					if z<Z[py,px]: Z[py,px] = z; I[py,px] = t
	return Z,I

def view(V,F,N,C,plain,elev,azim,fov,light,ambient): # V, N in Blender world (z up) -> RGB [RES,RES,3] in [0,1], object mask
	Rm = RD.R.quaternionToRotMatrix(RD.camera(RD.R.objectCenteredCamPos(1,azim,elev),0)) # world -> camera, as render_depth.render
	half = np.deg2rad(fov)/2
	cam = V@Rm.T+[0,0,-0.5/np.sin(half)*1.1] # the bounding sphere (radius 0.5: diagonal 1) fits in the frame
	depth,f = -cam[:,2],RES/2/np.tan(half)
	_,I = rasterId(np.stack([RES/2+f*cam[:,0]/depth,RES/2-f*cam[:,1]/depth,-1/depth],axis=1),F,RES,RES,plain) # 1/depth is linear on screen
	shade = ambient+(1-ambient)*np.abs((N@Rm.T)@light) # two-sided: ShapeNet normals are not consistently oriented
	m = I>=0; img = np.zeros([RES,RES,3]); img[m] = (C*shade[:,None])[I[m]]
	return img,m

def renderModel(CAD): # None if done, else what went wrong
	file = "{0}/{1}.npy".format(out,CAD)
	if os.path.exists(file): return None
	try:
		with zipfile.ZipFile(RD.ZIP) as z: V,F,C,T = loadMesh(z,CAD)
	except KeyError: return "not in the zip: "+CAD
	V = RD.toBlender(V)
	N = np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N /= np.linalg.norm(N,axis=1,keepdims=True)+1e-12
	rng = np.random.default_rng(zlib.crc32(CAD.encode())) # per model: reruns give the same views
	cams = np.stack([rng.uniform(-5,50,VIEWS),rng.uniform(0,360,VIEWS),rng.uniform(10,50,VIEWS)],axis=1)
	views = []
	for elev,azim,fov in cams:
		light = rng.uniform([-1,0.2,0.3],[1,1,1]); light /= np.linalg.norm(light) # camera frame: from above and in front
		img,m = view(V,F,N,C,(~T).astype(np.float64),elev,azim,fov,light,rng.uniform(0.25,0.5))
		if m.sum()<10: return "empty render: "+CAD
		views.append(P.cropPhoto(Image.fromarray((img*255).round().astype(np.uint8)),Image.fromarray(m.astype(np.uint8)*255),**P.CROP[128]))
	np.save(file[:-4]+".cam.npy",cams.astype(np.float32))
	np.save(file,np.stack(views)) # last: its existence marks the model done
	return None

if __name__=="__main__":
	splits = ("test",) if "--test" in sys.argv else ("train","test")
	CADs = sorted({l.strip().split("/")[1] for s in splits for l in open("data/{0}_{1}.list".format(RD.CAT,s))})
	os.makedirs(out,exist_ok=True)
	with Pool(12) as pool: problems = [p for p in pool.imap_unordered(renderModel,CADs,chunksize=4) if p]
	print("{0}: {1} models, {2} problems".format(RD.CAT,len(CADs),len(problems)),*problems[:20],sep="\n")
	sample = [c for c in CADs[::max(1,len(CADs)//8)][:8] if os.path.exists("{0}/{1}.npy".format(out,c))]
	r2n2 = lambda c: np.load("data/{0}_inputRGB128/{1}.npy".format(RD.CAT,c))[0]
	assert all(np.load("{0}/{1}.npy".format(out,c)).shape==(VIEWS,128,128,3) for c in sample)
	Image.fromarray(np.concatenate([np.concatenate([r2n2(c)]+list(np.load("{0}/{1}.npy".format(out,c))[::4]),axis=1) for c in sample])).save(out+"_preview.png")
	print("saved",out,"and",out+"_preview.png (first column: an R2N2 view of the same model)")
