# reconstruct the Pix3D chair photos with TripoSR (MIT licence, one image -> mesh), as a reference point for our model
# same photos and GT masks as prepare_pix3d.py, in TripoSR's own input format: 512 px, chair at 85% of the frame, on gray
# writes results_p1/pred_triposr_<N>.npz: points [N,20000,3] float16 sampled on each mesh (in TripoSR's camera-relative frame),
#        count [N], img [N], seconds [N,2] (image -> triplane, triplane -> mesh), peakMB (peak GPU memory of torch tensors)
# then: python -I score_aligned.py data/pix3d_download results_p1/pred_triposr_<N>.npz
# needs torch (the ~/depth venv) and a TripoSR checkout:
#   ~/depth/bin/python -I eval_triposr.py ~/TripoSR data/pix3d_download [N]   (N: evenly spaced photos, for a quick test)
#   --masks=data/pix3d_masks/<rembg model>: cut out by the automatic masks from prepare_masks.py instead (pred_triposr-<rembg model>_<N>.npz)
import numpy as np,json,os,sys,time,types
import torch
from skimage.measure import marching_cubes
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import prepare_pix3d as P

def mcubes(vol,level): # stands in for torchmcubes (needs a CUDA build); same output order: vertices as (z,y,x) grid indices
	try: v,f,_,_ = marching_cubes(vol.cpu().numpy(),level)
	except (ValueError,RuntimeError): return torch.zeros(0,3),torch.zeros(0,3,dtype=torch.long) # no surface at this level
	return torch.from_numpy(v[:,::-1].copy()).float(),torch.from_numpy(f.astype(np.int64))
sys.modules["torchmcubes"] = types.ModuleType("torchmcubes"); sys.modules["torchmcubes"].marching_cubes = mcubes
sys.modules["rembg"] = types.ModuleType("rembg") # only used for background removal; we cut out with the GT masks
sys.path.insert(0,os.path.expanduser(sys.argv[1]))
from tsr.system import TSR
# the checkpoint uses transformers 4.x ViT names; 5.x renamed the same pre-LN layers (load is strict, so a miss fails loudly)
VIT_RENAME = [("encoder.layer.","layers."),("attention.attention.query","attention.q_proj"),("attention.attention.key","attention.k_proj"),
			  ("attention.attention.value","attention.v_proj"),("attention.output.dense","attention.o_proj"),("intermediate.dense","mlp.fc1"),("output.dense","mlp.fc2")]
def renamed(key):
	if key.startswith("image_tokenizer.model.encoder.layer."):
		for a,b in VIT_RENAME: key = key.replace(a,b)
	return key
loadStrict = TSR.load_state_dict
TSR.load_state_dict = lambda self,sd,*a,**k: loadStrict(self,{ renamed(n):v for n,v in sd.items() },*a,**k)

POINTS = 20000 # about what our model outputs (~21.6K points per photo on Pix3D)
masks = next((a.split("=",1)[1].rstrip("/") for a in sys.argv if a.startswith("--masks=")),None)
sys.argv = [a for a in sys.argv if not a.startswith("--masks=")]
src = sys.argv[2]
photos = json.load(open("data/pix3d_chair/info.json"))
if len(sys.argv)>3: photos = photos[::max(1,len(photos)//int(sys.argv[3]))][:int(sys.argv[3])]
entry = { e["img"]:e for e in json.load(open(os.path.join(src,"pix3d.json"))) }
out = "results_p1/pred_triposr{0}_{1}.npz".format("-"+os.path.basename(masks) if masks else "",len(photos))
partial = out[:-4]+"_partial.npz" # progress, so a crash loses at most 100 photos

model = TSR.from_pretrained("stabilityai/TripoSR",config_name="config.yaml",weight_name="model.ckpt").to("cuda").eval()
model.renderer.set_chunk_size(8192) # run.py's default
points,count,seconds = np.zeros([len(photos),POINTS,3],np.float16),np.zeros(len(photos),int),np.zeros([len(photos),2])
start = 0
if os.path.exists(partial):
	d = np.load(partial); start = int(d["done"]); points[:start],count[:start],seconds[:start] = d["points"][:start],d["count"][:start],d["seconds"][:start]
	print("resuming at photo",start,flush=True)
torch.cuda.reset_peak_memory_stats()
for k in range(start,len(photos)):
	e = entry[photos[k]["img"]]
	img = P.Image.fromarray(P.cropPhoto(P.Image.open(os.path.join(src,e["img"])),P.openMask(src,e,masks),size=512,fill=0.85,bg=127.5))
	torch.cuda.synchronize(); t0 = time.time()
	with torch.no_grad(): codes = model([img],device="cuda")
	torch.cuda.synchronize(); t1 = time.time()
	mesh = model.extract_mesh(codes,False,resolution=256)[0] # run.py's default resolution
	t2 = time.time()
	seconds[k] = t1-t0,t2-t1
	if len(mesh.faces): points[k],count[k] = P.samplePoints(np.asarray(mesh.vertices),np.asarray(mesh.faces),POINTS,np.random.default_rng(k)),POINTS
	if (k+1)%100==0 or k+1==len(photos):
		print("{0}/{1}, {2:.2f}s to triplane + {3:.2f}s to mesh per photo, {4} empty".format(k+1,len(photos),*seconds[start:k+1].mean(0),(count[:k+1]==0).sum()),flush=True)
		np.savez(partial,points=points,count=count,seconds=seconds,done=k+1)
np.savez(out,points=points,count=count,img=np.array([p["img"] for p in photos]),frame="camera",seconds=seconds,peakMB=torch.cuda.max_memory_allocated()/2**20)
os.remove(partial)
print("saved",out,"peak GPU memory {0:.0f} MB".format(torch.cuda.max_memory_allocated()/2**20))
