import numpy as np
import scipy.linalg
import scipy.ndimage
import scipy.io
import os,time
import threading
import tensorflow as tf
import util

class Loader():
	def __init__(self,opt,loadNovel=True,loadFixedOut=False,loadTest=False):
		self.loadNovel = loadNovel
		self.loadFixedOut = loadFixedOut
		self.loadTest = loadTest
		# --category may list several synsets (comma-separated): chunks then hold the same number of models from each
		self.CADs,self.cats = [],[]
		for cat in opt.category.split(","):
			with open("data/{0}_{1}.list".format(cat,"test" if loadTest else "train")) as file:
				ids = sorted(line.strip().split("/")[1] for line in file if line.strip())
			self.CADs += ids; self.cats += [cat]*len(ids)
		self.cats = np.array(self.cats)
		# one RNG per thread (loader thread / training loop), so a seed gives the same data order every run;
		# fromIt is part of the seed so a resumed run doesn't replay the first chunks
		seed = None if opt.seed is None else [opt.seed,getattr(opt,"fromIt",0)]
		self.chunkRng = np.random.RandomState(None if seed is None else seed+[0])
		self.batchRng = np.random.RandomState(None if seed is None else seed+[1])
		self.loadPoints = loadNovel and getattr(opt,"lambdaCD",0)>0 # GT surface points for the Chamfer loss
		self.pointRng = np.random.RandomState(None if seed is None else seed+[2]) # own RNG: batches stay the same as with lambdaCD=0
		self.augRng = np.random.RandomState(None if seed is None else seed+[3]) # --augment, same reason
	def loadChunk(self,opt,loadRange=None):
		data = {}
		if loadRange is not None: idx = np.arange(loadRange[0],loadRange[1])
		elif len(set(self.cats))==1: idx = self.chunkRng.permutation(len(self.CADs))[:opt.chunkSize]
		else: idx = self.balanced(opt.chunkSize)
		chunkSize = len(idx)
		# preallocate memory
		data["image_in"] = np.ones([chunkSize,24,opt.inH,opt.inW,opt.inC],dtype=np.float32)
		if self.loadNovel:
			data["depth"] = np.ones([chunkSize,opt.sampleN,opt.H,opt.W],dtype=np.float32)
			data["mask"] = np.ones([chunkSize,opt.sampleN,opt.H,opt.W],dtype=bool)
			data["trans"] = np.ones([chunkSize,opt.sampleN,4],dtype=np.float32)
		if self.loadFixedOut:
			data["depth_fixedOut"] = np.ones([chunkSize,opt.outViewN,opt.outH,opt.outW],dtype=np.float32)
			data["mask_fixedOut"] = np.ones([chunkSize,opt.outViewN,opt.outH,opt.outW],dtype=bool)
		# load data
		for c in range(chunkSize):
			CAD,cat = self.CADs[idx[c]],self.cats[idx[c]]
			data["image_in"][c] = loadInput(opt,"data/{0}_input{1}/"+CAD+".npy",cat)
			if self.loadNovel:
				rawData = scipy.io.loadmat("data/{0}_depth/{1}.mat".format(cat,CAD))
				depth = rawData["Z"]
				trans = rawData["trans"]
				mask = depth!=0
				depth[~mask] = opt.renderDepth
				# store data
				data["depth"][c] = depth
				data["mask"][c] = mask
				data["trans"][c] = trans
			if self.loadFixedOut:
				rawData_fixed = scipy.io.loadmat("data/{0}_depth_fixed{1}/{2}.mat".format(cat,opt.outViewN,CAD))
				depth_fixed = rawData_fixed["Z"]
				mask_fixed = depth_fixed!=0
				depth_fixed[~mask_fixed] = opt.renderDepth
				# store data
				data["depth_fixedOut"][c] = depth_fixed
				data["mask_fixedOut"][c] = mask_fixed
		if self.loadFixedOut: # self-check: the preallocated all-True mask was overwritten (a mis-indented block once left it, and pretraining learned "every point on")
			assert not data["mask_fixedOut"].all(axis=(1,2,3)).any(),"fixed-view targets not loaded"
		if self.loadPoints:
			data["points"] = np.stack([np.load("data/{0}_points/{1}.npy".format(self.cats[i],self.CADs[i])) for i in idx])
		self.pendingChunk = data
	def balanced(self,n): # n model indices, an equal share (+-1) from each category, in random order
		cats = sorted(set(self.cats))
		share = [n//len(cats)+(k<n%len(cats)) for k in range(len(cats))]
		idx = np.concatenate([self.chunkRng.choice(np.flatnonzero(self.cats==c),s,replace=False) for c,s in zip(cats,share)])
		return idx[self.chunkRng.permutation(n)]
	def shipChunk(self):
		self.readyChunk,self.pendingChunk = self.pendingChunk,None

# encoder input in [0,1]: RGB, plus depth and mask channels with --inputDepth
# pathFormat has {0} = category and {1} = RGB / DM, e.g. "data/{0}_input{1}/<CAD>.npy"
# 64 px RGB is the authors' renders (inputRGB); other sizes come from prepare_r2n2.py / prepare_pix3d.py (e.g. inputRGB128)
def loadInput(opt,pathFormat,category=None):
	size = "" if opt.inH==64 else str(opt.inH)
	assert not (opt.inputDepth and size),"depth channels exist for 64 px inputs only"
	category = category or opt.category
	rgb = np.load(pathFormat.format(category,"RGB"+size))/255.0
	return np.concatenate([rgb,np.load(pathFormat.format(category,"DM"))/255.0],axis=-1) if opt.inputDepth else rgb

# --augment: make the clean renders look more like cut-out photos, without moving the chair (the GT stays valid)
# the background is the gray 127.5 of prepare_pix3d.CROP[128] in both renders and photos, so only the chair's look changes:
# colour/brightness/contrast/saturation/gamma, blur (photos are downscaled, renders are 137 px), sensor noise, and a
# 1-px eroded cut-out edge (rembg tends to shave thin legs). images [B,H,W,3] in [0,1]
BG = 127.5/255
def augment(images,rng):
	out = images.copy()
	for img in out:
		obj = (np.abs(img-BG)>2.5/255).any(axis=-1) # chair pixels (the gray background is exact in the renders)
		if not obj.any(): continue
		x = img[obj]
		mean = x.mean(axis=0)
		x = mean+(x-mean)*rng.uniform(0.6,1.4) # contrast
		x = x*rng.uniform(0.6,1.4)*rng.uniform(0.85,1.15,size=3) # brightness, colour cast
		grey = x.mean(axis=1,keepdims=True); x = grey+(x-grey)*rng.uniform(0.5,1.5) # saturation
		img[obj] = np.clip(x,0,1)**rng.uniform(0.7,1.4) # gamma
		if rng.rand()<0.3: img[obj&~scipy.ndimage.binary_erosion(obj)] = BG # eroded edge
		if rng.rand()<0.5: img[:] = scipy.ndimage.gaussian_filter(img,sigma=(rng.uniform(0.3,1.2),)*2+(0,))
		img += rng.normal(0,rng.uniform(0,0.03),size=img.shape)*obj[...,None] # sensor noise
	return np.clip(out,0,1)

# make training batch
def makeBatch(opt,dataloader,PH):
	data = dataloader.readyChunk
	inputImage,targetTrans,depthGT,maskGT,*pointsGT = PH
	rng = dataloader.batchRng
	modelIdx = rng.permutation(opt.chunkSize)[:opt.batchSize]
	modelIdxTile = np.tile(modelIdx,[opt.novelN,1]).T
	angleIdx = rng.randint(24,size=[opt.batchSize])
	sampleIdx = rng.randint(opt.sampleN,size=[opt.batchSize,opt.novelN])
	batch = {
		inputImage: augment(data["image_in"][modelIdx,angleIdx],dataloader.augRng) if getattr(opt,"augment",False) else data["image_in"][modelIdx,angleIdx],
		targetTrans: data["trans"][modelIdxTile,sampleIdx],
		depthGT: np.expand_dims(data["depth"][modelIdxTile,sampleIdx],axis=-1),
		maskGT: np.expand_dims(data["mask"][modelIdxTile,sampleIdx],axis=-1)
	}
	if pointsGT: # Chamfer loss: a fresh random subset of each chair's GT points
		B,n,_ = pointsGT[0].get_shape().as_list()
		pointIdx = dataloader.pointRng.randint(data["points"].shape[1],size=[B,n])
		batch[pointsGT[0]] = data["points"][modelIdx[:,None],pointIdx]
	return batch

# make training batch
def makeBatchFixed(opt,dataloader,PH):
	data = dataloader.readyChunk
	inputImage,depthGT,maskGT = PH
	rng = dataloader.batchRng
	modelIdx = rng.permutation(opt.chunkSize)[:opt.batchSize]
	angleIdx = rng.randint(24,size=[opt.batchSize])
	batch = {
		inputImage: data["image_in"][modelIdx,angleIdx],
		depthGT: np.transpose(data["depth_fixedOut"][modelIdx],axes=[0,2,3,1]),
		maskGT: np.transpose(data["mask_fixedOut"][modelIdx],axes=[0,2,3,1])
	}
	return batch
