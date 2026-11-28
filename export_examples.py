# export a few Pix3D test photos in 3D for CloudCompare: the GT and each model's cloud, aligned into the GT frame (MODE) exactly
# as score_aligned.py scored them, plus preview.png (rows: photos; columns: photo, GT, each model with its F@1%)
# photos are picked at random (seed 0), not by how well any model did on them
# usage: python -I export_examples.py data/pix3d_download results_p1/examples results_p1/pred_<name>_2894.npz ...  [--picks=1620.jpg,...]
import numpy as np,json,os,sys
from PIL import Image,ImageDraw
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import prepare_pix3d as P,score_aligned as S
from mat2ply import writePLY

pickArg = next((a.split("=",1)[1] for a in sys.argv if a.startswith("--picks=")),None) # --picks=1620.jpg,2343.jpg,...: these photos instead
args = [a for a in sys.argv[1:] if not a.startswith("--picks=")]
src,out,preds = args[0],args[1],args[2:]
PHOTOS,TILE,MODE = 12,192,"free" # MODE: a score_aligned.py mode; "free" shows shape only, with any pose error forgiven
entry = { e["img"]:e for e in json.load(open(os.path.join(src,"pix3d.json"))) }

def render(V): # orthographic view from the front-left, 20 degrees above; nearer points darker and drawn over farther ones
	az,el = np.radians(45),np.radians(20)
	c = np.array([np.cos(el)*np.cos(az),np.sin(el),np.cos(el)*np.sin(az)]) # towards the viewer (the chair faces +x)
	r = np.cross([0,1,0],c); r /= np.linalg.norm(r)
	u = np.cross(c,r)
	V = V[np.argsort(V@c)]
	px = np.clip(((V@r+0.6)/1.2*(TILE-2)).astype(int),0,TILE-2)
	py = np.clip(((0.6-V@u)/1.2*(TILE-2)).astype(int),0,TILE-2)
	shade = (200-170*np.clip((V@c+0.6)/1.2,0,1)).astype(np.uint8)
	img = np.full([TILE,TILE],255,np.uint8)
	for dy in (0,1):
		for dx in (0,1): img[py+dy,px+dx] = shade
	return np.repeat(img[...,None],3,axis=-1)

def label(tile,text):
	im = Image.fromarray(tile); ImageDraw.Draw(im).text((4,4),text,fill=(200,0,0)); return np.asarray(im)

os.makedirs(out,exist_ok=True)
rows,picks,imgs = None,None,None
for path in preds:
	S.load(src,path)
	if picks is None:
		imgs = S.imgs
		names = [os.path.basename(i) for i in imgs]
		picks = [names.index(p) for p in pickArg.split(",")] if pickArg else sorted(np.random.default_rng(0).choice(len(imgs),PHOTOS,replace=False))
		rows = []
		for i,k in enumerate(picks):
			e = entry[imgs[k]]
			photo = P.cropPhoto(P.Image.open(os.path.join(src,e["img"])),P.Image.open(os.path.join(src,e["mask"])),size=TILE)
			Image.fromarray(photo).save("{0}/{1:02d}_photo.png".format(out,i))
			Vgt = S.loadGT(k)[0]
			writePLY("{0}/{1:02d}_gt.ply".format(out,i),Vgt)
			rows.append([label(photo,"{0} ({1})".format(os.path.basename(e["img"]),e["img_source"])),label(render(Vgt),"GT")])
	assert S.imgs==imgs,"pred files list different photos"
	saved = np.load("results_p1/metrics_{0}-{1}_{2}.npz".format(S.name,MODE,S.N))["allMetrics"][:,0]
	if S.frame=="camera": S.CONVENTION = S.findConvention()
	for i,k in enumerate(picks):
		cloud = S.aligned(k)[0].get(MODE,np.zeros([0,3]))
		score = S.scorePhoto(k)[S.MODES.index(MODE)]
		assert np.allclose(score,saved[k],equal_nan=True),"exported cloud differs from the scored one: {0} photo {1}".format(S.name,k)
		writePLY("{0}/{1:02d}_{2}.ply".format(out,i,S.name),cloud)
		rows[i].append(label(render(cloud),"{0} F@1% {1:.3f}".format(S.name.replace("-ft_it10000","").replace("-s1",""),score[2]))) # keeps a filter suffix (-sor2)
Image.fromarray(np.concatenate([np.concatenate(r,axis=1) for r in rows],axis=0)).save(out+"/preview.png")
print("saved",len(picks),"photos to",out)
