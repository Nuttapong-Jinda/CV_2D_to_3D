# object detection on Pix3D photos, to find which object in a busy photo (a room, a dining set, a collage) is the one to cut out
# keeps every box above a low threshold; pick_box.py chooses one, so the choice can be tuned without running the detector again
# detectors (transformers): owlv2 and gdino are prompted with the category name, rtdetr is a COCO detector (chair, couch, dining table)
# writes data/pix3d_boxes/<detector>_<photos>.json: [{img, size:[w,h], boxes:[[x0,y0,x1,y1,score,label],...]}] in photo pixels
# usage (~/depth, torch): python -I prepare_boxes.py data/pix3d_download owlv2|gdino|rtdetr select|chair [N]  (N: first N photos, a smoke test)
#        python -I prepare_boxes.py --photos <category> <out.json> photo.jpg ...  (any photos, gdino: what reconstruct.py runs)
#          category "auto": one prompt per name in AUTO; pick_box.pickAny chooses the object's box and SigLIP names the category of that crop
#          (whole photo if no box), stored as "category" in each row. Right on 160 Pix3D photos (40 per category): gdino's labels 80%,
#          SigLIP 93% (chair 35/40, sofa 39/40, table 35/40, wardrobe 40/40; 1 of 120 non-chairs called chair)
import numpy as np,json,os,sys,io,time,zipfile,torch
from PIL import Image
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))) # pick_box (run with -I, which leaves the script's folder off the path)
import pick_box

if sys.argv[1]=="--photos": # the detector run-automask-dev.sh picked
	src,det,(category,path),archive = "","gdino",sys.argv[2:4],None
	entries = [dict(img=p,category=category) for p in sys.argv[4:]]
else: # which: select, or a Pix3D category (chair, table, sofa, wardrobe); --auto: category unknown, as reconstruct.py (gdino-auto_<which>.json)
	args = [a for a in sys.argv[1:] if not a.startswith("--")]
	src,det,which = args[:3]
	auto = "--auto" in sys.argv
	entries = [e for e in json.load(open(os.path.join(src,"pix3d.json"))) if not (e["truncated"] or e["occluded"] or e["slightly_occluded"])]
	if which!="select": entries = sorted((e for e in entries if e["category"]==which),key=lambda e: (e["model"],e["img"])) # = prepare_pix3d.py
	else: entries = [x for c in ["table","desk","sofa"] for x in (lambda l: l[::len(l)//100][:100])(sorted((e for e in entries if e["category"]==c),key=lambda e: e["img"]))] # = prepare_masks.py
	if auto: entries = [dict(e,category="auto") for e in entries]
	if len(args)>3: entries = entries[:int(args[3])]
	archive = zipfile.ZipFile(os.path.join(src,"pix3d.zip")) # only the chairs are unpacked
	path = "data/pix3d_boxes/{0}{1}_{2}{3}.json".format(det,"-auto" if auto else "",which,"" if len(args)<=3 else "_"+args[3])
device = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.05
AUTO = pick_box.CATEGORIES
SIGLIP = ("google/siglip-base-patch16-224","7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed") # Apache-2.0, safetensors, pinned commit
PROMPTS = { "chair":["a photo of a chair."],"sofa":["a photo of a sofa."],"table":["a photo of a table."],"cabinet":["a photo of a cabinet.","a photo of a wardrobe."] }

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
if entries and entries[0]["category"]=="auto":
	from transformers import AutoModel
	clipProcessor = AutoProcessor.from_pretrained(SIGLIP[0],revision=SIGLIP[1])
	clipModel = AutoModel.from_pretrained(SIGLIP[0],revision=SIGLIP[1],use_safetensors=True).to(device).eval()
	texts,owner = zip(*[(t,c) for c in AUTO for t in PROMPTS[c]])

@torch.no_grad()
def classify(img,boxes): # category of the object pick_box.pickAny would choose (SigLIP zero-shot on its crop)
	box,_ = pick_box.pickAny(boxes,img.size)
	if box: img = img.crop(pick_box.padBox(box,img.size))
	inputs = clipProcessor(text=list(texts),images=img,padding="max_length",return_tensors="pt").to(device)
	return owner[int(clipModel(**inputs).logits_per_image[0].argmax())]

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
		if category=="auto": return sorted((b for c in AUTO for b in detect(img,c)),key=lambda b: -b[4]) # labels = prompts, for pickAny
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
	if e["category"]=="auto": rows[-1]["category"] = classify(img,rows[-1]["boxes"])
	seconds.append(time.time()-t)
	if (k+1)%500==0: print("{0}/{1}".format(k+1,len(entries)),flush=True)
os.makedirs(os.path.dirname(path) or ".",exist_ok=True)
with open(path,"w") as f: f.write("[\n"+",\n".join(json.dumps(r) for r in rows)+"\n]\n")
print(path,len(rows),"photos, median {0:.3f}s per photo on {1}, {2:.1f} boxes per photo, {3} with none".format(
	float(np.median(seconds[1:] or seconds)),device,np.mean([len(r["boxes"]) for r in rows]),sum(not r["boxes"] for r in rows)))
