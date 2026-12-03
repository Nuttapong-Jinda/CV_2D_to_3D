# choose the one box in a photo that is the object to reconstruct, from prepare_boxes.py's detections (used by prepare_masks.py --boxes)
# rule: score * area^ALPHA * centredness^BETA among boxes of the category's labels; photos with none keep the whole photo
# (tried: x the share of the whole-photo cut-out inside the box: rtdetr 0.7843 vs 0.7818, not worth a second rembg pass)
# usage (tune the rule; Pix3D GT bbox and masks): python -I pick_box.py data/pix3d_download data/pix3d_boxes/<detector>_select.json [birefnet-general-fp16]
import numpy as np,json,os,sys,io,zipfile
from PIL import Image

LABELS = { "chair":["chair"],"sofa":["sofa"],"table":["diningtable","table"],"desk":["diningtable","desk"] } # rtdetr names its COCO classes the VOC way (diningtable, sofa); owlv2/gdino: the prompt
RULE = dict(alpha=1.0,beta=1.0,pad=0.0) # set from the tuning run below (table, desk, sofa photos only, never chairs)

CATEGORIES = ["chair","sofa","table","cabinet"] # what prepare_boxes.py --photos auto asks for (its AUTO prompt)

def categoryOf(label): # gdino's matched phrase -> one of CATEGORIES (a merged phrase like "chair sofa" -> the first named), else None
	return next((c for c in CATEGORIES if c in label.split()),None)

def best(boxes,size,keep,alpha=RULE["alpha"],beta=RULE["beta"]): # the top box (and its label) among those whose label passes keep
	w,h = size
	top,label,value = None,None,-1
	for x0,y0,x1,y1,s,l in boxes:
		if not keep(l): continue
		area = (x1-x0)*(y1-y0)/(w*h)
		centre = max(0,1-np.hypot((x0+x1)/2/w-0.5,(y0+y1)/2/h-0.5)/np.hypot(0.5,0.5))
		v = s*area**alpha*centre**beta
		if v>value: top,label,value = [x0,y0,x1,y1],l,v
	return top,label

def pick(boxes,size,category,alpha=RULE["alpha"],beta=RULE["beta"],**_):
	return best(boxes,size,lambda l: l in LABELS.get(category,[category]),alpha,beta)[0]

def pickAny(boxes,size): # for prepare_boxes.py --photos auto: (box, category) of the object to reconstruct, (None, None) if nothing found
	box,label = best(boxes,size,lambda l: categoryOf(l) is not None)
	return box,(categoryOf(label) if box else None)

def padBox(box,size,pad=RULE["pad"],**_): # integer pixel box grown by pad x its side on each edge, clipped to the photo
	x0,y0,x1,y1 = box; w,h = size; dx,dy = (x1-x0)*pad,(y1-y0)*pad
	return [max(0,int(x0-dx)),max(0,int(y0-dy)),min(w,int(np.ceil(x1+dx))),min(h,int(np.ceil(y1+dy)))]

def inBox(m,b): # mask array [h,w] with everything outside the integer box b set to 0
	out = np.zeros_like(m); out[b[1]:b[3],b[0]:b[2]] = m[b[1]:b[3],b[0]:b[2]]; return out

def boxIoU(a,b):
	i = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
	return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)

if __name__=="__main__":
	src,boxFile = sys.argv[1:3]
	mm = sys.argv[3] if len(sys.argv)>3 else "birefnet-general-fp16"
	entry = { e["img"]:e for e in json.load(open(os.path.join(src,"pix3d.json"))) }
	rows = json.load(open(boxFile))
	archive = zipfile.ZipFile(os.path.join(src,"pix3d.zip"))
	def openImage(path):
		file = os.path.join(src,path)
		return Image.open(file if os.path.exists(file) else io.BytesIO(archive.read(path)))
	gts,fulls = [],[]
	for r in rows:
		e = entry[r["img"]]
		gts.append(np.asarray(openImage(e["mask"]).convert("L"))>127)
		fulls.append(np.asarray(Image.open("data/pix3d_masks/{0}/{1}.png".format(mm,os.path.splitext(r["img"][4:])[0])))>127)
	def iou(a,b): return (a&b).sum()/max(1,(a|b).sum())
	full = np.array([iou(m,g) for m,g in zip(fulls,gts)])
	oracle = np.array([iou(inBox(m,padBox(entry[r["img"]]["bbox"],r["size"],0.05)),g) for r,m,g in zip(rows,fulls,gts)])
	print("{0}: {1} photos; whole-photo mask IoU {2:.4f} (<0.5: {3:.3f}); in the GT bbox +5%: {4:.4f} (<0.5: {5:.3f})".format(
		os.path.basename(boxFile),len(rows),full.mean(),(full<0.5).mean(),oracle.mean(),(oracle<0.5).mean()))
	results = []
	for alpha in [0,0.5,1,2]:
		for beta in [0,1,2]:
			picks = [pick(r["boxes"],r["size"],entry[r["img"]]["category"],alpha,beta) for r in rows]
			hit = np.array([b is not None and boxIoU(b,entry[r["img"]]["bbox"])>0.5 for r,b in zip(rows,picks)])
			for pad in [0,0.05,0.1]:
				s = np.array([iou(inBox(m,padBox(b,r["size"],pad)) if b else m,g) for r,b,m,g in zip(rows,picks,fulls,gts)])
				results.append((s.mean(),alpha,beta,pad,hit.mean(),(s<0.5).mean(),sum(b is None for b in picks)))
	print("mask IoU  alpha beta pad  box hit(IoU>0.5)  <0.5  no box   (whole-photo cut-out kept inside the box)")
	for r in sorted(results,reverse=True)[:8]: print("{0:.4f}    {1:<5} {2:<4} {3:<4} {4:.3f}             {5:.3f} {6}".format(*r))
	r = next(x for x in results if (x[1],x[2],x[3])==(RULE["alpha"],RULE["beta"],RULE["pad"]))
	print("RULE",RULE,"-> mask IoU {0:.4f}, box hit {1:.3f}".format(r[0],r[4]))
