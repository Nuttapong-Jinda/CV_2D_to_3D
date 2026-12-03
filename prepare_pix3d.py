# turn the Pix3D chairs (real photos + their matched CAD models) into a test set like the ShapeNet one
# keeps the standard subset: chairs that are not truncated, occluded or slightly occluded (2,894 photos)
# writes data/pix3d_chair/
#   inputRGB.npy   [N,64,64,3] uint8: chair cut out by its mask, on white, square crop with the chair filling the frame (like the training renders)
#   info.json      per photo: img, model, img_source (sorted by model, so evaluate_metrics.py loads each GT once)
#   gt/<model>.npy [100000,3] float32: points on the CAD surface in the ShapeNet test GT frame (y up, chair back towards -x, bbox centred, diagonal 1)
#   preview.png    the first 96 inputs, to eyeball
#   inputRGB128.npy with the optional size argument 128: gray background, chair at 90% of the frame (like prepare_r2n2.py)
#   inputRGB128-<rembg model>.npy with a mask folder from prepare_masks.py: cut out by the automatic masks instead of Pix3D's (real use)
# usage: python -I prepare_pix3d.py data/pix3d_download [128 [data/pix3d_masks/<rembg model>]] [--category=<Pix3D category>]   (the folder with pix3d.json, img/, mask/, model/)
#   --category: sofa, table, wardrobe, ... (default chair) -> data/pix3d_<category>/; the same frame conversion (Pix3D models face +z's opposite in all categories)
import numpy as np,json,os,sys,zlib
from functools import partial
from multiprocessing import Pool
from PIL import Image

CATEGORY = next((a.split("=")[1] for a in sys.argv if a.startswith("--category=")),"chair")
args = [a for a in sys.argv[1:] if not a.startswith("--")] # sys.argv stays as it is: prepare_r2n2.py imports this and reads its own flags
src,out = args[0] if args else None,"data/pix3d_"+CATEGORY
SIZE,FILL,GT_N = 64,63/64,100000 # training renders: chair's longest side ~63 of 64 px
CROP = { 64:{},128:dict(size=128,fill=0.9,bg=127.5) } # cropPhoto settings per input size, shared with prepare_r2n2.py
# Pix3D model frame: +x left, +y up, +z away from the viewer of the front view (= towards the chair back)
# test GT frame: +y up, chair back towards -x  ->  x_gt = -z, y_gt = y, z_gt = x (a proper rotation)
TO_GT = np.array([[0,0,-1],[0,1,0],[1,0,0]],dtype=np.float64)

def modelKey(path): # model/chair/<name>/model.obj -> <name>; swivel chairs have one obj per photo (seat turned): <name>__<obj name>
	name,obj = path.split("/")[-2:]
	return name if obj=="model.obj" else name+"__"+obj[:-len(".obj")]

def loadObj(path): # vertices [V,3], triangles [F,3]; polygons are fan-triangulated
	V,F = [],[]
	for line in open(path,errors="ignore"):
		t = line.split()
		if not t: continue
		if t[0]=="v": V.append([float(x) for x in t[1:4]])
		elif t[0]=="f":
			idx = [int(x.split("/")[0]) for x in t[1:]]
			idx = [i-1 if i>0 else len(V)+i for i in idx] # 1-based; negative = relative to the end
			F += [[idx[0],idx[k],idx[k+1]] for k in range(1,len(idx)-1)]
	return np.array(V),np.array(F)

def samplePoints(V,F,n,rng): # uniform on the surface: triangles picked by area, then a uniform point inside
	a,b,c = V[F[:,0]],V[F[:,1]],V[F[:,2]]
	area = np.linalg.norm(np.cross(b-a,c-a),axis=1)
	tri = rng.choice(len(F),n,p=area/area.sum())
	u,v = rng.random(n),rng.random(n)
	flip = u+v>1
	u[flip],v[flip] = 1-u[flip],1-v[flip]
	return a[tri]+u[:,None]*(b[tri]-a[tri])+v[:,None]*(c[tri]-a[tri])

def normalize(P): # like the test GT: bbox centred at the origin, bbox diagonal 1
	P = P-(P.max(0)+P.min(0))/2
	return P/np.linalg.norm(P.max(0)-P.min(0))

def cropPhoto(img,mask,size=SIZE,fill=FILL,bg=255): # cut out by the mask, paste on bg (white), square box around the chair, resize
	m = (np.asarray(mask.convert("L"),dtype=np.float32)/255)[...,None]
	comp = np.asarray(img.convert("RGB"),dtype=np.float32)*m+bg*(1-m)
	ys,xs = np.where(m[...,0]>0.5)
	side = max(ys.max()-ys.min(),xs.max()-xs.min())+1
	half = int(np.ceil(side/fill/2))
	cy,cx = (ys.min()+ys.max()+1)//2,(xs.min()+xs.max()+1)//2
	comp = np.pad(comp,((half,half),(half,half),(0,0)),constant_values=bg) # bg where the box leaves the photo
	box = comp[cy:cy+2*half,cx:cx+2*half] # = [cy-half,cy+half) before padding
	return np.asarray(Image.fromarray(box.round().astype(np.uint8)).resize((size,size),Image.LANCZOS))

def prepareGT(path): # samples and saves one model's GT (skipped if saved); returns the backrest's mean x (nan if no clear top)
	key = modelKey(path)
	file = "{0}/gt/{1}.npy".format(out,key)
	if os.path.exists(file): P = np.load(file)
	else:
		rng = np.random.default_rng(zlib.crc32(key.encode())) # per model, so parallel runs are reproducible
		P = normalize(samplePoints(*loadObj(os.path.join(src,path)),GT_N,rng)@TO_GT.T).astype(np.float32)
		np.save(file,P)
	top = P[P[:,1]>np.percentile(P[:,1],80)] # top 20% = the backrest for most chairs (empty for flat-topped stools)
	return top[:,0].mean() if len(top) else np.nan

def openMask(src,e,masks=None): # Pix3D's GT mask, or the automatic one from prepare_masks.py; an empty automatic mask keeps the whole photo
	if not masks: return Image.open(os.path.join(src,e["mask"]))
	m = Image.open("{0}/{1}.png".format(masks,os.path.splitext(e["img"][len("img/"):])[0]))
	return m if np.asarray(m).max()>127 else Image.new("L",m.size,255)

def preparePhoto(e,masks=None,**crop):
	img,mask = Image.open(os.path.join(src,e["img"])),openMask(src,e,masks)
	assert img.size==mask.size,"photo and mask differ in size: "+e["img"]
	return cropPhoto(img,mask,**crop)

if __name__=="__main__":
	entries = [e for e in json.load(open(os.path.join(src,"pix3d.json"))) if e["category"]==CATEGORY
			   and not (e["truncated"] or e["occluded"] or e["slightly_occluded"])]
	entries.sort(key=lambda e: (e["model"],e["img"]))
	models = sorted({e["model"] for e in entries})
	keys = [modelKey(m) for m in models]
	assert len(set(keys))==len(keys),"two models map to one GT file"
	print("{0} {1} photos, {2} CAD models".format(len(entries),CATEGORY,len(models)),flush=True)
	os.makedirs(out+"/gt",exist_ok=True)
	with Pool(8) as pool:
		backX = np.array(pool.map(prepareGT,models))
		print("GT done",flush=True)
		size = int(args[1]) if len(args)>1 else SIZE
		masks = args[2].rstrip("/") if len(args)>2 else None
		images = np.stack(pool.map(partial(preparePhoto,masks=masks,**CROP[size]),entries,chunksize=16))
	tag = ("" if size==SIZE else str(size))+("-"+os.path.basename(masks) if masks else "")
	np.save(out+"/inputRGB{0}.npy".format(tag),images)
	json.dump([{ "img":e["img"],"model":modelKey(e["model"]),"img_source":e["img_source"] } for e in entries],open(out+"/info.json","w"),indent=1)
	Image.fromarray(np.concatenate([np.concatenate(list(images[r*16:(r+1)*16]),axis=1) for r in range(6)],axis=0)).save(out+"/preview{0}.png".format(tag))
	# self-check of TO_GT: the backrest (top of the chair) should sit towards -x, as in the ShapeNet test GT
	if CATEGORY=="chair": print("backrest towards -x in {0:.0%} of {1} models ({2} flat-topped)".format(np.mean(backX[~np.isnan(backX)]<0),len(backX),np.isnan(backX).sum()))
	print("saved {0} photos to {1}".format(len(images),out))
