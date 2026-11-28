# precompute the depth + mask input channels (for --inputDepth) with Depth Anything V2 Small (Apache-2.0)
# from the 64x64 RGB inputs, with one rule for ShapeNet renders and Pix3D photos so train and test inputs match:
#   mask:  255 where the pixel is not background white (any channel < 250), else 0
#          shortcut: saturated white surfaces in some renders get holes; filling enclosed holes (even only at chair-like depth)
#          also filled real gaps between legs and rungs, so it was dropped. Upgrade: render true input masks with render/.
#   depth: the model's relative inverse depth (near = high), stretched per image to [0,255] between its 2nd and
#          98th percentile inside the mask (the scale of monocular depth is unknown), 0 outside
# writes data/<category>_inputDM/<CAD>.npy [24,64,64,2] uint8 (train + test chairs), data/pix3d_chair/inputDM.npy [N,64,64,2] uint8,
#        and data/depth_preview.png (ShapeNet row, then Pix3D row; each column: RGB, depth, mask)
# needs torch + transformers, not TF:  ~/depth/bin/python depth_input.py
import numpy as np,os
import torch,torch.nn.functional as F
from transformers import AutoModelForDepthEstimation
from PIL import Image

CATEGORY,RES,BATCH = "03001627",266,192 # the model sees the 64x64 input upscaled to 266 px (a multiple of its 14 px patches)
MEAN = torch.tensor([0.485,0.456,0.406]).view(1,3,1,1).cuda()
STD = torch.tensor([0.229,0.224,0.225]).view(1,3,1,1).cuda()
model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").cuda().eval().half()

@torch.no_grad()
def depthMask(rgb): # [N,64,64,3] uint8 -> [N,64,64,2] uint8 (depth, mask)
	out = []
	for s in range(0,len(rgb),BATCH):
		x = torch.from_numpy(rgb[s:s+BATCH]).cuda().permute(0,3,1,2).float()/255
		x = F.interpolate(x,size=(RES,RES),mode="bicubic",align_corners=False).clamp(0,1)
		d = model(pixel_values=((x-MEAN)/STD).half()).predicted_depth.float().unsqueeze(1) # [B,1,h,w], larger = nearer
		out.append(F.interpolate(d,size=rgb.shape[1:3],mode="area")[:,0].cpu().numpy())
	d = np.concatenate(out)
	mask = rgb.min(axis=-1)<250
	dm = np.zeros(rgb.shape[:3]+(2,),dtype=np.uint8)
	for i in np.nonzero(mask.sum(axis=(1,2))>=2)[0]:
		lo,hi = np.percentile(d[i][mask[i]],[2,98])
		dm[i,:,:,0] = np.where(mask[i],np.clip((d[i]-lo)/max(hi-lo,1e-6),0,1)*255,0).round()
	dm[...,1] = mask*255
	return dm

def tiles(rgb,dm): # one column per image: RGB over depth over mask
	gray = lambda c: np.repeat(c[...,None],3,axis=-1)
	return np.concatenate([np.concatenate([r,gray(m[...,0]),gray(m[...,1])],axis=0) for r,m in zip(rgb,dm)],axis=1)

if __name__=="__main__":
	CADs = sorted({l.strip().split("/")[1] for split in ("train","test") for l in open("data/{0}_{1}.list".format(CATEGORY,split))})
	path = lambda CAD,kind: "data/{0}_input{1}/{2}.npy".format(CATEGORY,kind,CAD)
	os.makedirs("data/{0}_inputDM".format(CATEGORY),exist_ok=True)
	todo = [c for c in CADs if not os.path.exists(path(c,"DM"))]
	print("{0} chairs, {1} to do".format(len(CADs),len(todo)),flush=True)
	for k in range(0,len(todo),8): # 8 chairs x 24 views per pass
		chunk = todo[k:k+8]
		dm = depthMask(np.concatenate([np.load(path(c,"RGB")) for c in chunk]))
		for j,c in enumerate(chunk): np.save(path(c,"DM"),dm[j*24:(j+1)*24])
		if (k//8+1)%100==0: print(k+len(chunk),"chairs done",flush=True)
	rgbP = np.load("data/pix3d_chair/inputRGB.npy")
	dmP = depthMask(rgbP)
	np.save("data/pix3d_chair/inputDM.npy",dmP)
	rgbS = np.load(path(CADs[0],"RGB"))[::3]
	preview = np.concatenate([tiles(rgbS,np.load(path(CADs[0],"DM"))[::3]),tiles(rgbP[::360][:8],dmP[::360][:8])],axis=0)
	Image.fromarray(preview).resize((preview.shape[1]*2,preview.shape[0]*2),Image.NEAREST).save("data/depth_preview.png")
	print("done: ShapeNet mask covers {0:.0%} of pixels, Pix3D {1:.0%}".format(np.load(path(CADs[0],"DM"))[...,1].mean()/255,dmP[...,1].mean()/255))
