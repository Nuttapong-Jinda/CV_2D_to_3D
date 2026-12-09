# automatic chair masks for real use: background removal with rembg, scored against the Pix3D GT masks (IoU)
# the mask model is chosen on Pix3D photos of other furniture (tables, desks, sofas), so the chair test set is not used to pick it
# writes data/pix3d_masks/<rembg model>/<category>/<photo>.png (8-bit soft mask) for the chosen photos
# usage: python prepare_masks.py data/pix3d_download <rembg model> select   (300 non-chair photos: pick the model)
#        python prepare_masks.py data/pix3d_download <rembg model> chair    (the 2,894 test chairs, for prepare_pix3d.py / eval_triposr.py; or table, sofa, wardrobe)
#        ... --boxes=data/pix3d_boxes/<detector>_<photos>.json: keep only the part of the cut-out inside the box pick_box.py chooses (busy photos)
#            (reuses data/pix3d_masks/<rembg model>/ when made); [--crop=0.1]: instead run rembg on the box grown by 10% only (no better on select)
import numpy as np,json,os,sys,io,time,zipfile
from PIL import Image
from rembg import new_session,remove

import pick_box
opts = dict(a[2:].split("=",1) for a in sys.argv if a.startswith("--"))
src,model,which = [a for a in sys.argv[1:] if not a.startswith("--")][:3]
pad = float(opts.get("crop",pick_box.RULE["pad"]))
out = "data/pix3d_masks/"+model+("-"+os.path.basename(opts["boxes"]).split("_")[0] if "boxes" in opts else "")+("-crop"+opts["crop"] if "crop" in opts else "")
boxes = { r["img"]:r for r in json.load(open(opts["boxes"])) } if "boxes" in opts else None
entries = [e for e in json.load(open(os.path.join(src,"pix3d.json"))) if not (e["truncated"] or e["occluded"] or e["slightly_occluded"])]
if which!="select": entries = sorted((e for e in entries if e["category"]==which),key=lambda e: (e["model"],e["img"])) # = prepare_pix3d.py
else: entries = [x for c in ["table","desk","sofa"] for x in (lambda l: l[::len(l)//100][:100])(sorted((e for e in entries if e["category"]==c),key=lambda e: e["img"]))]
archive = zipfile.ZipFile(os.path.join(src,"pix3d.zip")) # only the chairs are unpacked

def openImage(path):
	file = os.path.join(src,path)
	return Image.open(file if os.path.exists(file) else io.BytesIO(archive.read(path)))

def iou(a,b): return (a&b).sum()/max(1,(a|b).sum())

session = new_session(model,providers=["CUDAExecutionProvider","CPUExecutionProvider"])
scores,empty,seconds = [],0,[]
for k,e in enumerate(entries):
	path = "{0}/{1}.png".format(out,os.path.splitext(e["img"][len("img/"):])[0])
	mask = None
	if os.path.exists(path): # resume: masks already made are kept (seconds then covers the new ones only)
		try: mask = Image.open(path); mask.load()
		except OSError: mask = None # cut short by a shutdown: make it again
	if mask is None:
		img = openImage(e["img"]).convert("RGB")
		t = time.time()
		r = boxes and boxes[e["img"]] # rows from prepare_boxes.py --auto carry SigLIP's category: the box is chosen as reconstruct.py does
		box = r and (pick_box.pickAny(r["boxes"],img.size)[0] if "category" in r else pick_box.pick(r["boxes"],img.size,e["category"]))
		whole = path.replace(out,"data/pix3d_masks/"+model,1)
		b = box and pick_box.padBox(box,img.size,pad)
		if box and "crop" in opts: mask = Image.new("L",img.size,0); mask.paste(remove(img.crop(b),session=session,only_mask=True),b[:2])
		else:
			mask = Image.open(whole) if boxes and os.path.exists(whole) else remove(img,session=session,only_mask=True)
			if box: mask = Image.fromarray(pick_box.inBox(np.asarray(mask),b)) # outside the box is background
		seconds.append(time.time()-t)
		assert mask.size==img.size
		os.makedirs(os.path.dirname(path),exist_ok=True)
		mask.save(path+".tmp","PNG"); os.replace(path+".tmp",path) # a shutdown mid-write leaves no half mask
	pred,gt = np.asarray(mask)>127,np.asarray(openImage(e["mask"]).convert("L"))>127
	empty += not pred.any()
	scores.append(iou(pred,gt))
	if (k+1)%500==0: print("{0}/{1} IoU {2:.3f}".format(k+1,len(entries),np.mean(scores)),flush=True)
scores = np.array(scores)
row = dict(model=model,boxes=opts.get("boxes"),pad=pad if boxes else None,crop="crop" in opts,photos=which,n=len(scores),iou_mean=round(scores.mean(),4),iou_median=round(float(np.median(scores)),4),
		   below_0_8=round((scores<0.8).mean(),4),empty=int(empty),seconds=round(float(np.median(seconds[1:])),3) if len(seconds)>1 else None) # first call warms up the GPU
for c in sorted({e["category"] for e in entries}|({e["img_source"] for e in entries} if which=="chair" else set())):
	sel = np.array([c in (e["category"],e["img_source"]) for e in entries])
	row["iou_"+c] = round(scores[sel].mean(),4)
print(json.dumps(row))
with open("results_p1/masks.jsonl","a") as f: f.write(json.dumps(row)+"\n")
np.save("{0}/iou_{1}.npy".format(out,which),scores)
