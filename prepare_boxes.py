# object detection on Pix3D photos, to find which object in a busy photo (a room, a dining set, a collage) is the one to cut out
# keeps every box above a low threshold; pick_box.py chooses one, so the choice can be tuned without running the detector again
# detectors (transformers): owlv2 and gdino are prompted with the category name, rtdetr is a COCO detector (chair, couch, dining table)
# writes data/pix3d_boxes/<detector>_<photos>.json: [{img, size:[w,h], boxes:[[x0,y0,x1,y1,score,label],...]}] in photo pixels
# usage (~/depth, torch): python -I prepare_boxes.py data/pix3d_download owlv2|gdino|rtdetr select|chair [N]  (N: first N photos, a smoke test)
#        python -I prepare_boxes.py --photos <category> <out.json> photo.jpg ...  (any photos, gdino: what reconstruct.py runs)
import numpy as np,json,os,sys,io,time,zipfile,torch
from PIL import Image

if sys.argv[1]=="--photos": # the detector run-automask-dev.sh picked
	src,det,(category,path),archive = "","gdino",sys.argv[2:4],None
	entries = [dict(img=p,category=category) for p in sys.argv[4:]]
else:
	src,det,which = sys.argv[1:4]
	entries = [e for e in json.load(open(os.path.join(src,"pix3d.json"))) if not (e["truncated"] or e["occluded"] or e["slightly_occluded"])]
	if which=="chair": entries = sorted((e for e in entries if e["category"]=="chair"),key=lambda e: (e["model"],e["img"])) # = prepare_pix3d.py
	else: entries = [x for c in ["table","desk","sofa"] for x in (lambda l: l[::len(l)//100][:100])(sorted((e for e in entries if e["category"]==c),key=lambda e: e["img"]))] # = prepare_masks.py
	if len(sys.argv)>4: entries = entries[:int(sys.argv[4])]
	archive = zipfile.ZipFile(os.path.join(src,"pix3d.zip")) # only the chairs are unpacked
	path = "data/pix3d_boxes/{0}_{1}{2}.json".format(det,which,"" if len(sys.argv)<=4 else "_"+sys.argv[4])
device = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.05

def openImage(path):
	file = os.path.join(src,path)
	return Image.open(file if os.path.exists(file) else io.BytesIO(archive.read(path)))

if det=="owlv2":
	from transformers import Owlv2Processor,Owlv2ForObjectDetection
	name = "google/owlv2-base-patch16-ensemble"
	processor,model = Owlv2Processor.from_pretrained(name),Owlv2ForObjectDetection.from_pretrained(name)
elif det=="gdino":
	from transformers import AutoProcessor,AutoModelForZeroShotObjectDetection
	name = "IDEA-Research/grounding-dino-tiny"
	processor,model = AutoProcessor.from_pretrained(name),AutoModelForZeroShotObjectDetection.from_pretrained(name)
else:
	from transformers import RTDetrImageProcessor,RTDetrForObjectDetection
	name = "PekingU/rtdetr_r50vd"
	processor,model = RTDetrImageProcessor.from_pretrained(name),RTDetrForObjectDetection.from_pretrained(name)
model = model.to(device).eval()

@torch.no_grad()
def detect(img,category):
	w,h = img.size
	if det=="owlv2":
		inputs = processor(text=[["a photo of a "+category]],images=img,return_tensors="pt").to(device)
		out = model(**inputs)
		side = max(w,h) # owlv2 pads the photo to a square at the bottom right, so boxes are relative to that square
		r = processor.image_processor.post_process_object_detection(out,threshold=THRESHOLD,target_sizes=torch.tensor([[side,side]]))[0]
		labels = [category]*len(r["scores"])
	elif det=="gdino":
		inputs = processor(images=img,text=category+".",return_tensors="pt").to(device)
		out = model(**inputs)
		r = processor.post_process_grounded_object_detection(out,inputs.input_ids,threshold=THRESHOLD,text_threshold=THRESHOLD,target_sizes=[(h,w)])[0]
		labels = [category]*len(r["scores"])
	else:
		inputs = processor(images=img,return_tensors="pt").to(device)
		out = model(**inputs)
		r = processor.post_process_object_detection(out,threshold=THRESHOLD,target_sizes=torch.tensor([[h,w]]))[0]
		labels = [model.config.id2label[int(l)] for l in r["labels"]]
	boxes = r["boxes"].cpu().numpy().clip(0,[w,h,w,h]).round(1)
	return sorted(([*map(float,b),round(float(s),4),l] for b,s,l in zip(boxes,r["scores"].cpu().numpy(),labels)),key=lambda b: -b[4])[:30]

rows,seconds = [],[]
for k,e in enumerate(entries):
	img = openImage(e["img"]).convert("RGB")
	t = time.time()
	rows.append(dict(img=e["img"],size=list(img.size),boxes=detect(img,e["category"])))
	seconds.append(time.time()-t)
	if (k+1)%500==0: print("{0}/{1}".format(k+1,len(entries)),flush=True)
os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
with open(path,"w") as f: f.write("[\n"+",\n".join(json.dumps(r) for r in rows)+"\n]\n")
print(path,len(rows),"photos, median {0:.3f}s per photo on {1}, {2:.1f} boxes per photo, {3} with none".format(
	float(np.median(seconds[1:] or seconds)),device,np.mean([len(r["boxes"]) for r in rows]),sum(not r["boxes"] for r in rows)))
