# photo -> point cloud (.ply) of a chair, sofa, table or cabinet in one command, the whole real-use pipeline:
# find the object and its category (Grounding DINO, prepare_boxes.py) -> background removal (rembg), kept inside that box -> crop like the training renders
# -> encoder/decoder -> fuse3D -> keep mask > 0 -> .ply. The box matters for busy photos (rooms, dining sets, several chairs):
# Pix3D chairs pose-free F@1% 0.420 (rembg only) -> 0.464 (with the box; 0.472 with the GT bbox, 0.503 with the GT mask) for the P4 model;
# the default is now its --augment retrain: 0.472 with the box, 0.509 with the GT mask
# the model follows the detected category: chairs -> CHAIR_MODEL (the above), anything else -> MULTI_MODEL (trained on all four;
#   pretrain 100k: Pix3D GT mask pose-free F@1% table 0.480, sofa 0.418, wardrobe 0.313, but chair 0.484, hence two models;
#   real use (this pipeline) table 0.436, sofa 0.400, wardrobe 0.285, test split +0.030/+0.013/+0.019 over the 50k-pretrain model). Old chair-only script: reconstruct_chair.py
#   the category: SigLIP on the detected object's crop (prepare_boxes.py --photos auto, ~1.4 s/photo): 93% right on 160 Pix3D photos;
#   chairs 35/40 (the rest -> MULTI_MODEL, a small loss), non-chairs sent to the chair model 1/120; --category=chair forces it
# output frame: y up, object facing +x, bounding-box diagonal ~1 (no real-world scale, no colour)
# usage (WSL, ~/pcg activated): python reconstruct.py photo.jpg [more photos] [--outDir=dir] [--maskModel=<rembg model>]
#   writes <outDir, default the photo's folder>/<name>.ply and <name>_input.png (what the model saw: check the cut-out there)
#   --mesh: also <name>.obj, a closed surface made from the cloud (mesh.py: density + Taubin smoothing, ~0.3 s)
#   --dropJump=<share>: drop that share of the points with the largest depth jump to their neighbours (haze between a front and a back
#     surface; transform.keepByDepthJump). 0.05 on Pix3D test chairs, real use: acc -4.7%, F@1% +0.010, legs +0.011 (all CIs clear of 0)
#   a photo with a transparent background is used as it is (its alpha is the mask, no rembg, no box)
#   --boxPython: a python with torch + transformers (the detector; run as a separate process: its cuDNN clashes with TensorFlow's);
#   --noBox: rembg on the whole photo. If the detector fails or finds nothing, the whole photo is used (with a warning)
#   --category=auto (default): detect chair/sofa/table/cabinet and pick the model; or name one to force it (detector prompt and model)
#   model options as in evaluate_metrics.py (--load, --arch, --inSize, --group); --load overrides the per-category choice
import numpy as np,os,sys,time,argparse,json,subprocess,tempfile
from PIL import Image

parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("photos",nargs="+")
parser.add_argument("--outDir",default="")
parser.add_argument("--maskModel",default="birefnet-general-fp16",help="rembg model (picked with prepare_masks.py on non-chair Pix3D photos: IoU 0.75, 0.6 s on an RTX 4060; needs rembg[fp16])")
parser.add_argument("--category",default="auto",help="auto: detect which of pick_box.CATEGORIES it is; else what to look for (the detector prompt)")
parser.add_argument("--boxPython",default="~/depth/bin/python")
parser.add_argument("--noBox",action="store_true")
parser.add_argument("--mesh",action="store_true")
parser.add_argument("--dropJump",type=float,default=0.0)
recOpt,rest = parser.parse_known_args()
CHAIR_MODEL,MULTI_MODEL = "resn-128g100k-cd1e7aug-s1-ft_it10000","resn-4cat100k-cd1e7aug-s1-ft_it10000"
userLoad = any(a.startswith("--load") for a in rest)
sys.argv[1:] = ["--group=p1","--arch=resnet","--inSize=128x128","--load="+CHAIR_MODEL]+rest # later flags win

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import graph,transform,options,util
from prepare_pix3d import cropPhoto,CROP
from mat2ply import writePLY
import pick_box,mesh

boxes = {}
if not recOpt.noBox: # before TensorFlow takes the GPU
	t = time.time()
	with tempfile.TemporaryDirectory() as tmp:
		env = { k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH" }
		run = subprocess.run([os.path.expanduser(recOpt.boxPython),"-I",os.path.join(os.path.dirname(os.path.abspath(__file__)),"prepare_boxes.py"),
							  "--photos",recOpt.category,tmp+"/boxes.json"]+recOpt.photos,env=env,capture_output=True,text=True)
		if run.returncode==0: boxes = { r["img"]:r for r in json.load(open(tmp+"/boxes.json")) }
		else: print("warning: the detector failed, using whole photos:\n"+run.stderr[-2000:],flush=True)
	print("  detector {0:.1f}s for {1} photos (includes loading it)".format(time.time()-t,len(recOpt.photos)),flush=True)

opt = options.set(training=False)
opt.batchSize = 1
assert not opt.inputDepth,"depth-input models need a depth map, which a photo does not have"
with tf.device("/gpu:0"):
	inputImage = tf.placeholder(tf.float32,shape=[1,opt.inH,opt.inW,opt.inC])
	encoder = graph.encoder if opt.arch=="original" else graph.encoder_resnet
	decoder = graph.decoder if opt.arch=="original" else graph.decoder_resnet
	XYZ,maskLogit = decoder(opt,encoder(opt,inputImage))
	XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,tf.nn.l2_normalize(opt.fuseTrans,axis=1)) # [1,3,VHW],[1,1,VHW]

session = None
def getMask(img,path): # (mask, category): alpha if the photo is already cut out, else rembg inside the picked box; an empty mask keeps the whole photo (as prepare_pix3d.openMask)
	global session
	box,category = None,(None if recOpt.category=="auto" else recOpt.category)
	if path in boxes:
		if category: box = pick_box.pick(boxes[path]["boxes"],img.size,category)
		else: box,category = pick_box.pickAny(boxes[path]["boxes"],img.size)[0],boxes[path]["category"] # SigLIP's (prepare_boxes.py)
		if not box: print("  warning: no {0} found in {1}, using the whole photo".format(category,path),flush=True)
	if img.mode in ("RGBA","LA") and np.asarray(img.getchannel("A")).min()<128: return img.getchannel("A"),category
	if session is None:
		from rembg import new_session
		session = new_session(recOpt.maskModel,providers=["CUDAExecutionProvider","CPUExecutionProvider"])
	from rembg import remove
	m = np.asarray(remove(img.convert("RGB"),session=session,only_mask=True))
	if box: # = prepare_masks.py --boxes
		m = pick_box.inBox(m,pick_box.padBox(box,img.size))
	return (Image.fromarray(m) if m.max()>127 else Image.new("L",img.size,255)),category

crops,loads = [],[]
for k,path in enumerate(recOpt.photos): # all cut-outs before TensorFlow opens the GPU: sharing it with rembg made rembg ~15x slower
	img = Image.open(path)
	t = time.time()
	mask,category = getMask(img,path)
	crops.append(cropPhoto(img,mask,**CROP[opt.inH]))
	loads.append(opt.load if userLoad else CHAIR_MODEL if category=="chair" else MULTI_MODEL) # unknown -> the model that knows all four
	print("  mask {0:.2f}s {1}: {2}{3}".format(time.time()-t,path,category or "category unknown"," (includes loading rembg)" if k==0 else ""),flush=True)
session = None # frees rembg's GPU memory

tfConfig = tf.ConfigProto(allow_soft_placement=True)
tfConfig.gpu_options.allow_growth = True
with tf.Session(config=tfConfig) as sess:
	saver = tf.train.Saver()
	for k,(path,crop,load) in enumerate(sorted(zip(recOpt.photos,crops,loads),key=lambda x: x[2])): # one checkpoint restore per model
		if load!=opt.load or k==0:
			opt.load = load; util.restoreModel(opt,sess,saver); print("  using",load,flush=True)
		t1 = time.time()
		xyz,ml,xyzRaw,mlRaw = sess.run([XYZid,ML,XYZ,maskLogit],feed_dict={ inputImage:crop[None]/255.0 })
		t2 = time.time()
		on = ml[0,0]>0
		if recOpt.dropJump: on &= transform.keepByDepthJump(xyzRaw[0],mlRaw[0],recOpt.dropJump)
		pts = xyz[0].T[on]
		pts = np.stack([pts[:,0],pts[:,2],-pts[:,1]],axis=1) # the evaluation frame (evaluate_metrics.py): y up
		stem = os.path.join(recOpt.outDir or os.path.dirname(path),os.path.splitext(os.path.basename(path))[0])
		if recOpt.outDir: os.makedirs(recOpt.outDir,exist_ok=True)
		Image.fromarray(crop).save(stem+"_input.png")
		writePLY(stem+".ply",pts)
		if recOpt.mesh: mesh.writeOBJ(stem+".obj",*mesh.fromCloud(pts))
		print("  model {0:.3f}s{1}".format(t2-t1," (first photo: includes GPU warm-up)" if k==0 else ""),flush=True)
