# turn the 3D-R2N2 ShapeNet renderings (137 px RGBA, 24 random views per model) into 128 px encoder inputs (--inSize=128x128):
# each view is cut out by its alpha and cropped exactly like the Pix3D photos (prepare_pix3d.CROP[128]: gray, chair at 90%)
# reads <src>/ShapeNetRendering/03001627/<CAD>/rendering/00..23.png   (extract only the chairs from ShapeNetRendering.tgz:
#        python -I prepare_r2n2.py data/r2n2_download --extract)
# writes data/03001627_inputRGB128/<CAD>.npy [24,128,128,3] uint8 for every train/test chair, and a preview next to it
# usage: python -I prepare_r2n2.py data/r2n2_download [--category=<synset id, default 03001627>]
#   a category without data/<id>_{train,test}.list gets them here: every 5th sorted model is test (80/20, like the chairs' 5422/1356)
import numpy as np,os,sys,tarfile
from multiprocessing import Pool
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import prepare_pix3d as P

CATEGORY = next((a.split("=")[1] for a in sys.argv if a.startswith("--category=")),"03001627")
SIZE = 128
src = os.path.join(sys.argv[1],"ShapeNetRendering",CATEGORY)
out = "data/{0}_inputRGB{1}".format(CATEGORY,SIZE)

def extract(): # stream through the 12 GB archive once, keeping only this category; "data" filter refuses unsafe paths
	prefix = "ShapeNetRendering/{0}/".format(CATEGORY)
	with tarfile.open(os.path.join(sys.argv[1],"ShapeNetRendering.tgz"),"r|gz") as tar:
		for m in tar:
			if m.name.startswith(prefix): tar.extract(m,sys.argv[1],filter="data")

def prepare(CAD): # None if done, else what went wrong
	file = "{0}/{1}.npy".format(out,CAD)
	if os.path.exists(file): return None
	views = []
	for v in range(24):
		path = "{0}/{1}/rendering/{2:02d}.png".format(src,CAD,v)
		if not os.path.exists(path): return "missing "+path
		img = Image.open(path).convert("RGBA")
		alpha = img.getchannel("A")
		if (np.asarray(alpha)>127).sum()<10: return "empty render "+path
		views.append(P.cropPhoto(img,alpha,**P.CROP[SIZE]))
	np.save(file,np.stack(views))
	return None

if __name__=="__main__":
	if "--extract" in sys.argv: extract(); print("extracted",len(os.listdir(src)),"models to",src); sys.exit()
	if not os.path.exists("data/{0}_train.list".format(CATEGORY)):
		allCADs = sorted(os.listdir(src))
		for split,sel in (("train",[c for i,c in enumerate(allCADs) if i%5]),("test",allCADs[::5])):
			with open("data/{0}_{1}.list".format(CATEGORY,split),"w") as f: f.writelines("{0}/{1}\n".format(CATEGORY,c) for c in sel)
		print("wrote data/{0}_train.list and _test.list ({1} models, 80/20)".format(CATEGORY,len(allCADs)))
	CADs = sorted({l.strip().split("/")[1] for split in ("train","test") for l in open("data/{0}_{1}.list".format(CATEGORY,split))})
	os.makedirs(out,exist_ok=True)
	with Pool(12) as pool: problems = [p for p in pool.map(prepare,CADs,chunksize=16) if p]
	print("{0} models in the train/test lists, {1} problems".format(len(CADs),len(problems)),*problems[:10],sep="\n")
	sample = [np.load("{0}/{1}.npy".format(out,c)) for c in CADs[::850][:8] if os.path.exists("{0}/{1}.npy".format(out,c))]
	assert all(s.shape==(24,SIZE,SIZE,3) and s.dtype==np.uint8 for s in sample)
	Image.fromarray(np.concatenate([np.concatenate(list(s[::4]),axis=1) for s in sample],axis=0)).save(out+"_preview.png") # 8 chairs x 6 views
	print("saved",out,"and",out+"_preview.png")
