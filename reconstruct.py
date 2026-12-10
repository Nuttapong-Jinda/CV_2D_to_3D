# photo -> point cloud (.ply) of a chair, sofa, table or cabinet in one command, the whole real-use pipeline:
# find the object and its category (Grounding DINO, prepare_boxes.py) -> background removal (rembg), kept inside that box -> crop like the training renders
# -> encoder/decoder -> fuse3D -> keep mask > 0 -> .ply. The box matters for busy photos (rooms, dining sets, several chairs):
# Pix3D chairs pose-free F@1% 0.420 (rembg only) -> 0.464 (with the box; 0.472 with the GT bbox, 0.503 with the GT mask) for the P4 model;
# the default is now its --augment retrain: 0.472 with the box, 0.509 with the GT mask
# the model follows the detected category: chairs -> CHAIR_MODEL (the above), anything else -> MULTI_MODEL (trained on all four;
# pretrain 100k: Pix3D GT mask pose-free F@1% table 0.480, sofa 0.418, wardrobe 0.313, but chair 0.484, hence two models;
# real use (this pipeline) table 0.436, sofa 0.400, wardrobe 0.285, test split +0.030/+0.013/+0.019 over the 50k-pretrain model). Old chair-only script: reconstruct_chair.py
# the category: SigLIP on the detected object's crop (prepare_boxes.py --photos auto, ~1.4 s/photo): 93% right on 160 Pix3D photos;
# chairs 35/40 (the rest -> MULTI_MODEL, a small loss), non-chairs sent to the chair model 1/120; --category=chair forces it
# output frame: y up, object facing +x, bounding-box diagonal ~1 (no real-world scale, no colour)
# usage (WSL, ~/pcg activated): python reconstruct.py photo.jpg [more photos] [--outDir=dir] [--maskModel=<rembg model>]
# writes <outDir, default the photo's folder>/<name>.ply and <name>_input.png (what the model saw: check the cut-out there)
# --mesh: also <name>.obj, a closed surface made from the cloud (mesh.py: density + Taubin smoothing, ~0.3 s)
# --dropJump=<share>: drop that share of the points with the largest depth jump to their neighbours (haze between a front and a back
# surface; transform.keepByDepthJump). 0.05 on Pix3D test chairs, real use: acc -4.7%, F@1% +0.010, legs +0.011 (all CIs clear of 0)
# a photo with a transparent background is used as it is (its alpha is the mask, no rembg, no box)
# --boxPython: a python with torch + transformers (the detector; run as a separate process: its cuDNN clashes with TensorFlow's);
# --noBox: rembg on the whole photo. If the detector fails or finds nothing, the whole photo is used (with a warning)
# --category=auto (default): detect chair/sofa/table/cabinet and pick the model; or name one to force it (detector prompt and model)
# model options as in evaluate_metrics.py (--load, --arch, --inSize, --group); --load overrides the per-category choice
# --point=x,y | --box=x0,y0,x1,y1 (one photo): say WHICH object when the photo shows several (the pick that goes wrong in busy photos and
# catalogue shots). Pixels of the photo as an image viewer shows it (EXIF rotation applied), origin top-left, written with "=".
# --point: the detected box that holds the point (highest detector score if several; none holds it -> the default pick, with a note)
# --box: exactly this box; the category is taken from the detected box that overlaps it most (IoU >= 0.3), else pass --category=...
# --height=<m> | --width=<m> | --depth=<m> (one photo, one of them): a single photo cannot give real size, but one real dimension can:
# the cloud (and the .obj) is scaled so that dimension is that many metres, x/z centred, lowest point on y=0. Axes as measure_dims.py:
# depth = x (front-back), height = y, width = z. The other two come from the model's proportions, so they carry its proportion error.
# The size is the 0.5-99.5 percentile span (a few stray points do not set it), within about 1% of the full extent.
#
# changes in this version (same command line, same outputs; everything below is opt-in or a robustness fix):
# - EXIF orientation: phone photos are often stored sideways with an EXIF rotation tag. They are now rotated upright once, up front,
#   and that upright copy is what the detector, rembg and the crop all see (so the boxes and the mask always agree). Photos without
#   a rotation tag are used from their original file, untouched.
# - the "detector failed -> use the whole photo" fallback also covers a missing/unstartable --boxPython (subprocess.run used to
#   raise FileNotFoundError and kill the run before the fallback could happen)
# - one bad photo no longer aborts the batch: it is reported, the rest are processed, and the exit code is 1 if anything failed
# - output names can no longer silently overwrite each other (a/chair.jpg and b/chair.jpg with --outDir -> chair.ply, chair_2.ply)
# - missing input files and depth-input models give a clear one-line error instead of a traceback / bare assert
# - --denoise=<std ratio>: statistical outlier removal on the final cloud (off by default, see the flag's help)
# - runs from any folder: options.py and util.py open data/trans_fuse8.npy and models_<group>/ relative to the working directory, so the
#   script used to fail with a bare FileNotFoundError unless you had cd'd into the repo. It now makes the photo/--outDir/--boxPython paths
#   absolute and changes into the repo folder itself.
# - a checkpoint that cannot be found gets a warning up front with the file name that is expected, and a hint if loading it then fails;
#   it never stops the run by itself (restoreModel decides), and a model counts as loaded only after it really loaded
# - mesh.py (and its scikit-image dependency) is only imported with --mesh, and checked before any slow stage
# - transparency stored as a palette/colour-key (PNG-8, GIF, PNG with a tRNS chunk) is now recognised as an alpha mask; a fully
#   transparent photo gives a clear error instead of an empty-array crash in cropPhoto
# - an empty prediction (no point with mask > 0) is reported as a failure (with a pointer to <name>_input.png) instead of writing an empty .ply
# - a meshing problem (--mesh) costs only the .obj: the .ply is already written and the photo does not count as failed
# - the raw decoder output is only fetched from the GPU when --dropJump needs it
# - importable: nothing runs on import, the work happens in main()
# - --point / --box: choose the object by hand when the automatic pick is wrong (see above); with --box and a forced --category the
#   detector is skipped altogether
# - --height / --width / --depth: real-size output in metres (see above)

import numpy as np,os,sys,time,argparse,json,subprocess,tempfile,gc
from PIL import Image,ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
CHAIR_MODEL,MULTI_MODEL = "resn-128g100k-cd1e7aug-s1-ft_it10000","resn-4cat100k-cd1e7aug-s1-ft_it10000"
EXIF_ORIENTATION = 0x0112


def parseArgs():
	parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
	parser.add_argument("photos",nargs="+")
	parser.add_argument("--outDir",default="")
	parser.add_argument("--maskModel",default="birefnet-general-fp16",help="rembg model (picked with prepare_masks.py on non-chair Pix3D photos: IoU 0.75, 0.6 s on an RTX 4060; needs rembg[fp16])")
	parser.add_argument("--category",default="auto",help="auto: detect which of pick_box.CATEGORIES it is; else what to look for (the detector prompt)")
	parser.add_argument("--boxPython",default="~/depth/bin/python")
	parser.add_argument("--noBox",action="store_true")
	parser.add_argument("--mesh",action="store_true")
	parser.add_argument("--dropJump",type=float,default=0.0)
	parser.add_argument("--denoise",type=float,default=0.0,help="statistical outlier removal on the final cloud: drop points whose mean distance to their --denoiseK nearest neighbours is more than this many standard deviations above the average (try 2.0; 0 = off). Not benchmarked on Pix3D like --dropJump: check F@1% with evaluate_metrics.py before relying on it")
	parser.add_argument("--denoiseK",type=int,default=16)
	parser.add_argument("--point",default="",help="x,y in photo pixels: reconstruct the detected object that holds this point (one photo)")
	parser.add_argument("--box",default="",help="x0,y0,x1,y1 in photo pixels: reconstruct the object in exactly this box (one photo)")
	parser.add_argument("--height",type=float,default=None,help="real height in metres: scale the result to it (one photo)")
	parser.add_argument("--width",type=float,default=None,help="real width (left-right) in metres: scale the result to it (one photo)")
	parser.add_argument("--depth",type=float,default=None,help="real depth (front-back) in metres: scale the result to it (one photo)")
	return parser.parse_known_args()


def normalizePhoto(path,tmpDir,idx):
	"""the path the rest of the pipeline should read: `path` itself, or an upright PNG copy in tmpDir if the photo has an EXIF rotation"""
	with Image.open(path) as img:
		if img.getexif().get(EXIF_ORIENTATION,1) in (0,1): return path
		upright = ImageOps.exif_transpose(img)
		if upright.mode not in ("RGB","RGBA","L","LA"):
			upright = upright.convert("RGBA" if upright.mode=="P" and "transparency" in upright.info else "RGB")
		work = os.path.join(tmpDir,"{0:04d}.png".format(idx))
		upright.save(work)
	print(" {0}: EXIF rotation applied".format(path),flush=True)
	return work


def asRGBA(img):
	"""transparency can sit in img.info (PNG-8 palette, PNG colour key, GIF) instead of an alpha band: make it a real alpha band"""
	if img.mode in ("RGBA","LA"): return img
	if img.mode=="PA" or "transparency" in img.info: return img.convert("RGBA")
	return img


def checkpointExists(group,load):
	return os.path.exists("models_{0}/{1}.ckpt.index".format(group,load)) # what util.restoreModel opens (TF checkpoint v2: .index + .data-*)


def outputStems(photos,outDir):
	"""<folder>/<name> for each photo, made unique across the batch (name, name_2, name_3 ...)"""
	stems,seen = [],set()
	for path in photos:
		stem = os.path.join(outDir or os.path.dirname(path),os.path.splitext(os.path.basename(path))[0])
		unique,n = stem,1
		while unique in seen:
			n += 1
			unique = "{0}_{1}".format(stem,n)
		if unique!=stem: print(" warning: {0} would overwrite another output, writing {1}.* instead".format(path,os.path.basename(unique)),flush=True)
		seen.add(unique)
		stems.append(unique)
	return stems


def runDetector(recOpt,workPaths,tmp):
	"""{photo path: detector result}; empty if the detector is unavailable or fails (the whole photo is then used)"""
	t = time.time()
	boxes = {}
	exe = os.path.expanduser(recOpt.boxPython)
	out = os.path.join(tmp,"boxes.json")
	env = { k:v for k,v in os.environ.items() if k!="LD_LIBRARY_PATH" }
	try:
		run = subprocess.run([exe,"-I",os.path.join(HERE,"prepare_boxes.py"),"--photos",recOpt.category,out]+workPaths,env=env,capture_output=True,text=True)
	except OSError as e:
		print("warning: could not start the detector python ({0}: {1}), using whole photos.\n"
			"         point --boxPython at a python with torch + transformers, or pass --noBox to silence this".format(exe,e),flush=True)
		return boxes
	if run.returncode==0:
		with open(out) as f: boxes = { r["img"]:r for r in json.load(f) }
	else: print("warning: the detector failed, using whole photos:\n"+run.stderr[-2000:],flush=True)
	print(" detector {0:.1f}s for {1} photos (includes loading it)".format(time.time()-t,len(workPaths)),flush=True)
	return boxes


def parseNumbers(text,n,name):
	"""'1,2,3,4' -> [1.0,2.0,3.0,4.0]; exits with a one-line error if it is not n numbers"""
	try: v = [float(x) for x in text.split(",")]
	except ValueError: v = []
	if len(v)!=n or not all(np.isfinite(v)): sys.exit("error: --{0} needs {1} comma-separated numbers (written --{0}=...), got '{2}'".format(name,n,text))
	return v


def sizeRequest(recOpt):
	"""(which, metres) for the one of --height/--width/--depth that was given, or None; exits on a bad value or more than one"""
	given = [ (n,getattr(recOpt,n)) for n in ("height","width","depth") if getattr(recOpt,n) is not None ]
	if len(given)>1: sys.exit("error: give only one of --height, --width, --depth (one real dimension fixes the scale; the others follow from the model)")
	if not given: return None
	name,metres = given[0]
	if not np.isfinite(metres) or metres<=0: sys.exit("error: --{0} must be a positive number of metres, got {1}".format(name,metres))
	return name,metres


SIZE_AXIS = { "depth":0,"height":1,"width":2 } # the output frame: x front-back, y up, z left-right (as measure_dims.py)

def realSize(pts,which,metres,trim=0.5):
	"""(scale, shift): pts*scale+shift is in metres, `which` spans `metres` (trim..100-trim percentile span, so a few stray points do not
	set the size), x and z are centred on 0 and the lowest point sits on y=0"""
	if len(pts)<10: raise ValueError("too few points to measure")
	lo,hi = np.percentile(pts,[trim,100-trim],axis=0)
	span = hi-lo
	if not span[SIZE_AXIS[which]]>0: raise ValueError("the cloud has no extent along its {0} axis".format(which))
	scale = metres/span[SIZE_AXIS[which]]
	shift = -(lo+hi)/2*scale
	shift[1] = -lo[1]*scale
	return float(scale),shift


def iou(a,b):
	"""intersection over union of two [x0,y0,x1,y1] boxes"""
	i = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
	u = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i
	return i/u if u>0 else 0.0


def clipBox(box,size):
	"""a user's [x0,y0,x1,y1] clipped to the photo (corners in any order); ValueError if nothing usable is left"""
	w,h = size
	x0,y0,x1,y1 = box
	x0,x1 = sorted((min(max(x0,0),w),min(max(x1,0),w)))
	y0,y1 = sorted((min(max(y0,0),h),min(max(y1,0),h)))
	if x1-x0<2 or y1-y0<2: raise ValueError("--box {0} is outside the {1}x{2} photo or smaller than 2 pixels".format([round(v,1) for v in box],w,h))
	return [x0,y0,x1,y1]


def matchDetection(box,detections,minIoU=0.3):
	"""the detected [x0,y0,x1,y1,score,label] that overlaps `box` most, if its IoU is at least minIoU, else None"""
	best,value = None,minIoU
	for d in detections:
		v = iou(box,d[:4])
		if v>=value: best,value = d,v
	return best


def boxContaining(detections,point,keep):
	"""the detected box with the highest score among those (whose label passes keep) that hold the point; None if none does"""
	px,py = point
	hits = [ d for d in detections if keep(d[5]) and d[0]<=px<=d[2] and d[1]<=py<=d[3] ]
	return max(hits,key=lambda d: d[4]) if hits else None


def chooseTarget(pick_box,row,size,category,name,userBox=None,userPoint=None):
	"""which object to reconstruct: (box or None, category or None, [warnings]).
	row: prepare_boxes.py's result for this photo (None if there is none); category: None = auto; userBox/userPoint: --box/--point.
	Without --box/--point this is exactly the pick reconstruct.py always made (pick_box.pick / pickAny)"""
	notes = []
	dets = row["boxes"] if row else []
	keep = (lambda l: l in pick_box.LABELS.get(category,[category])) if category else (lambda l: pick_box.categoryOf(l) is not None)
	if userBox:
		box = clipBox(userBox,size)
		if not category:
			hit = matchDetection(box,dets)
			category = pick_box.categoryOf(hit[5]) if hit else None
			if not category: notes.append("category unknown for the box you gave in {0}: the multi-category model is used (add --category=chair to force the chair model)".format(name))
		return box,category,notes
	if userPoint:
		hit = boxContaining(dets,userPoint,keep) if row else None
		if hit: return hit[:4],category or pick_box.categoryOf(hit[5]),notes
		notes.append("{0}: {1}, using the default pick (try --box=x0,y0,x1,y1)".format(name,"no detected object holds the point you gave" if row else "--point needs the detector, which gave nothing"))
	if row:
		if category: box = pick_box.pick(dets,size,category)
		else: box,category = pick_box.pickAny(dets,size)[0],row.get("category") # SigLIP's (prepare_boxes.py)
		if not box: notes.append("no {0} found in {1}, using the whole photo".format(category,name))
		return box,category,notes
	return None,category,notes


def removeOutliers(pts,k,stdRatio):
	"""statistical outlier removal: mean distance to the k nearest neighbours <= mean + stdRatio*std over the cloud"""
	if stdRatio<=0 or len(pts)<=k+1: return pts
	from scipy.spatial import cKDTree
	dist,_ = cKDTree(pts).query(pts,k=k+1) # column 0 is the point itself
	meanDist = dist[:,1:].mean(axis=1)
	return pts[meanDist<=meanDist.mean()+stdRatio*meanDist.std()]


def main():
	recOpt,rest = parseArgs()
	missing = [p for p in recOpt.photos if not os.path.isfile(p)]
	if missing: sys.exit("error: not a file: "+", ".join(missing))
	userPoint = parseNumbers(recOpt.point,2,"point") if recOpt.point else None
	userBox = parseNumbers(recOpt.box,4,"box") if recOpt.box else None
	size = sizeRequest(recOpt) # (which, metres) or None
	if userPoint and userBox: sys.exit("error: give --point or --box, not both")
	if len(recOpt.photos)>1 and (userPoint or userBox or size): sys.exit("error: --point, --box, --height, --width and --depth describe one object: give one photo")
	userLoad = any(a.startswith("--load") for a in rest)
	# options.py / util.py use data/ and models_<group>/ relative to the working directory: work from the repo folder, whatever the
	# caller's folder was, so every path the person typed is made absolute first
	labels = list(recOpt.photos) # what the person typed, for messages
	recOpt.photos = [ os.path.abspath(p) for p in recOpt.photos ]
	if recOpt.outDir: recOpt.outDir = os.path.abspath(recOpt.outDir)
	exe = os.path.expanduser(recOpt.boxPython)
	if os.sep in exe: recOpt.boxPython = os.path.abspath(exe) # a bare name like python3 is looked up on PATH
	os.chdir(HERE)
	if HERE not in sys.path: sys.path.insert(0,HERE) # the repo's own modules (graph, options, ...) are imported by name
	if recOpt.mesh: # mesh.py imports scikit-image at the top, which nothing else here needs: only required (and checked up front) with --mesh
		try: import mesh
		except ImportError as e: sys.exit("error: --mesh needs scikit-image and scipy ({0}); pip install scikit-image scipy".format(e))
	sys.argv[1:] = ["--group=p1","--arch=resnet","--inSize=128x128","--load="+CHAIR_MODEL]+rest # later flags win

	# the repo's modules read sys.argv, so they are imported only now that it is set
	import tensorflow.compat.v1 as tf
	tf.disable_v2_behavior()
	import graph,transform,options,util
	from prepare_pix3d import cropPhoto,CROP
	from mat2ply import writePLY
	import pick_box

	if recOpt.outDir: os.makedirs(recOpt.outDir,exist_ok=True)
	stems = outputStems(recOpt.photos,recOpt.outDir)
	tStart = time.time()
	jobs,failed = [],[]

	opt = options.set(training=False)
	opt.batchSize = 1
	if opt.inputDepth: sys.exit("error: depth-input models need a depth map, which a photo does not have")
	if userLoad: wanted = [opt.load]
	elif recOpt.category=="auto": wanted = [CHAIR_MODEL,MULTI_MODEL] # which one depends on what the detector finds
	else: wanted = [CHAIR_MODEL if recOpt.category=="chair" else MULTI_MODEL]
	have = [ w for w in wanted if checkpointExists(opt.group,w) ]
	# the naming is the one RUN.md gives: models_p1/<name>.ckpt.index + <name>.ckpt.data-00000-of-00001 in the repo folder
	if not have: sys.exit("error: no checkpoint found. Expected in {0}/models_{1}/: {2} (each as .ckpt.index and .ckpt.data-00000-of-00001, see RUN.md section 1)".format(HERE,opt.group," or ".join(w+".ckpt" for w in wanted)))
	if len(have)<len(wanted): print(" note: {0} not found, photos that need it will fail".format(", ".join(w for w in wanted if w not in have)),flush=True)

	with tempfile.TemporaryDirectory() as tmp:
		workPaths = [ normalizePhoto(p,tmp,i) for i,p in enumerate(recOpt.photos) ]
		needDetector = not recOpt.noBox and not (userBox and recOpt.category!="auto") # --box + --category: nothing is left for it to say
		boxes = runDetector(recOpt,workPaths,tmp) if needDetector else {} # before TensorFlow takes the GPU

		with tf.device("/gpu:0"):
			inputImage = tf.placeholder(tf.float32,shape=[1,opt.inH,opt.inW,opt.inC])
			encoder = graph.encoder if opt.arch=="original" else graph.encoder_resnet
			decoder = graph.decoder if opt.arch=="original" else graph.decoder_resnet
			XYZ,maskLogit = decoder(opt,encoder(opt,inputImage))
			XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,tf.nn.l2_normalize(opt.fuseTrans,axis=1)) # [1,3,VHW],[1,1,VHW]

		rembgState = { "session":None }
		def getMask(img,path,label): # (mask, category): alpha if the photo is already cut out, else rembg inside the picked box; an empty mask keeps the whole photo (as prepare_pix3d.openMask)
			box,category,notes = chooseTarget(pick_box,boxes.get(path),img.size,(None if recOpt.category=="auto" else recOpt.category),label,userBox,userPoint)
			for note in notes: print(" warning: "+note,flush=True)
			if img.mode in ("RGBA","LA"):
				alpha = np.asarray(img.getchannel("A"))
				if alpha.max()<128: raise ValueError("the photo is fully transparent")
				if alpha.min()<128: return img.getchannel("A"),category
			if rembgState["session"] is None:
				from rembg import new_session
				rembgState["session"] = new_session(recOpt.maskModel,providers=["CUDAExecutionProvider","CPUExecutionProvider"])
			from rembg import remove
			m = np.asarray(remove(img.convert("RGB"),session=rembgState["session"],only_mask=True))
			if box: # = prepare_masks.py --boxes
				m = pick_box.inBox(m,pick_box.padBox(box,img.size))
			return (Image.fromarray(m) if m.max()>127 else Image.new("L",img.size,255)),category

		for k,(path,work,stem) in enumerate(zip(labels,workPaths,stems)): # all cut-outs before TensorFlow opens the GPU: sharing it with rembg made rembg ~15x slower
			t = time.time()
			try:
				img = Image.open(work)
				img.load()
				img = asRGBA(img)
				mask,category = getMask(img,work,path)
				crop = cropPhoto(img,mask,**CROP[opt.inH])
			except Exception as e:
				print(" FAILED {0}: {1}: {2}".format(path,type(e).__name__,e),flush=True)
				failed.append(path)
				continue
			load = opt.load if userLoad else CHAIR_MODEL if category=="chair" else MULTI_MODEL # unknown -> the model that knows all four
			jobs.append({ "path":path,"stem":stem,"crop":crop,"load":load })
			print(" mask {0:.2f}s {1}: {2}{3}".format(time.time()-t,path,category or "category unknown"," (includes loading rembg)" if k==0 else ""),flush=True)
		rembgState["session"] = None # frees rembg's GPU memory
		gc.collect()

	tfConfig = tf.ConfigProto(allow_soft_placement=True)
	tfConfig.gpu_options.allow_growth = True
	with tf.Session(config=tfConfig) as sess:
		saver = tf.train.Saver()
		current = None
		for k,job in enumerate(sorted(jobs,key=lambda j: j["load"])): # one checkpoint restore per model
			try:
				if job["load"]!=current:
					opt.load = job["load"]
					try: util.restoreModel(opt,sess,saver)
					except Exception as e:
						current = None # nothing usable is loaded: the next photo must try again, never run on half-restored weights
						hint = "" if checkpointExists(opt.group,job["load"]) else " (no models_{0}/{1}.ckpt.index either, see RUN.md)".format(opt.group,job["load"])
						raise RuntimeError("could not load checkpoint {0}{1}: {2}: {3}".format(job["load"],hint,type(e).__name__,e)) from e
					current = job["load"]
					print(" using",current,flush=True)
				t1 = time.time()
				fetches = [XYZid,ML]+([XYZ,maskLogit] if recOpt.dropJump else []) # the raw decoder output is only needed by --dropJump
				out = sess.run(fetches,feed_dict={ inputImage:job["crop"][None]/255.0 })
				t2 = time.time()
				xyz,ml = out[:2]
				on = ml[0,0]>0
				if recOpt.dropJump: on &= transform.keepByDepthJump(out[2][0],out[3][0],recOpt.dropJump)
				pts = xyz[0].T[on]
				pts = np.stack([pts[:,0],pts[:,2],-pts[:,1]],axis=1) # the evaluation frame (evaluate_metrics.py): y up
				Image.fromarray(job["crop"]).save(job["stem"]+"_input.png")
				if len(pts)==0: raise RuntimeError("the model predicted no points; check {0}_input.png for a bad cut-out".format(job["stem"]))
				nBefore = len(pts)
				pts = removeOutliers(pts,recOpt.denoiseK,recOpt.denoise)
				outPts,scale,shift = pts,1.0,np.zeros(3)
				if size:
					scale,shift = realSize(pts,*size)
					outPts = (pts*scale+shift).astype(pts.dtype) # the dtype writePLY has always been given
				writePLY(job["stem"]+".ply",outPts)
				if recOpt.mesh: # the .ply is already on disk, so a mesh problem costs only the .obj and does not fail the photo
					try:
						verts,faces = mesh.fromCloud(pts) # at the cloud's own scale (its voxel size assumes a diagonal of ~1); scaled afterwards
						if len(faces)==0: print(" warning: {0}: nothing solid enough to mesh, no .obj written".format(job["path"]),flush=True)
						else: mesh.writeOBJ(job["stem"]+".obj",verts*scale+shift if size else verts,faces)
					except Exception as e:
						print(" warning: {0}: meshing failed ({1}: {2}), the .ply is still written".format(job["path"],type(e).__name__,e),flush=True)
				dims = np.ptp(np.percentile(outPts,[0.5,99.5],axis=0),axis=0) # depth, height, width
				print(" model {0:.3f}s{1}: {2} points{3}{4} -> {5}.ply".format(t2-t1," (first photo: includes GPU warm-up)" if k==0 else "",len(pts),
					" ({0} outliers removed)".format(nBefore-len(pts)) if len(pts)!=nBefore else "",
					" [metres: depth {0:.2f} x height {1:.2f} x width {2:.2f}; only the {3} is yours, the rest is the model's proportions]".format(*dims,size[0]) if size else "",job["stem"]),flush=True)
			except Exception as e:
				print(" FAILED {0}: {1}: {2}".format(job["path"],type(e).__name__,e),flush=True)
				failed.append(job["path"])

	print("done: {0}/{1} photos in {2:.1f}s{3}".format(len(labels)-len(failed),len(labels),time.time()-tStart,
		"; failed: "+", ".join(failed) if failed else ""),flush=True)
	return 1 if failed else 0


if __name__=="__main__":
	sys.exit(main())