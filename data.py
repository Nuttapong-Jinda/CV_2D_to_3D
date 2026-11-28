import numpy as np
import scipy.linalg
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
		listFile = "data/{0}_{1}.list".format(opt.category,"test" if loadTest else "train")
		self.CADs = []
		with open(listFile) as file:
			for line in file:
				id = line.strip().split("/")[1]
				self.CADs.append(id)
		self.CADs.sort()
		# one RNG per thread (loader thread / training loop), so a seed gives the same data order every run;
		# fromIt is part of the seed so a resumed run doesn't replay the first chunks
		seed = None if opt.seed is None else [opt.seed,getattr(opt,"fromIt",0)]
		self.chunkRng = np.random.RandomState(None if seed is None else seed+[0])
		self.batchRng = np.random.RandomState(None if seed is None else seed+[1])
		self.loadPoints = loadNovel and getattr(opt,"lambdaCD",0)>0 # GT surface points for the Chamfer loss
		self.pointRng = np.random.RandomState(None if seed is None else seed+[2]) # own RNG: batches stay the same as with lambdaCD=0
	def loadChunk(self,opt,loadRange=None):
		data = {}
		if loadRange is not None: idx = np.arange(loadRange[0],loadRange[1])
		else: idx = self.chunkRng.permutation(len(self.CADs))[:opt.chunkSize]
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
			CAD = self.CADs[idx[c]]
			data["image_in"][c] = loadInput(opt,"data/{0}_input{1}/"+CAD+".npy")
			if self.loadNovel:
				rawData = scipy.io.loadmat("data/{0}_depth/{1}.mat".format(opt.category,CAD))
				depth = rawData["Z"]
				trans = rawData["trans"]
				mask = depth!=0
				depth[~mask] = opt.renderDepth
				# store data
				data["depth"][c] = depth
				data["mask"][c] = mask
				data["trans"][c] = trans
		if self.loadPoints:
			data["points"] = np.stack([np.load("data/{0}_points/{1}.npy".format(opt.category,self.CADs[i])) for i in idx])
			if self.loadFixedOut:
				rawData_fixed = scipy.io.loadmat("data/{0}_depth_fixed{1}/{2}.mat".format(opt.category,opt.outViewN,CAD))
				depth_fixed = rawData_fixed["Z"]
				mask_fixed = depth_fixed!=0
				depth_fixed[~mask_fixed] = opt.renderDepth
				# store data
				data["depth_fixedOut"][c] = depth_fixed
				data["mask_fixedOut"][c] = mask_fixed
		self.pendingChunk = data
	def shipChunk(self):
		self.readyChunk,self.pendingChunk = self.pendingChunk,None

# encoder input in [0,1]: RGB, plus depth and mask channels with --inputDepth
# pathFormat has {0} = category and {1} = RGB / DM, e.g. "data/{0}_input{1}/<CAD>.npy"
# 64 px RGB is the authors' renders (inputRGB); other sizes come from prepare_r2n2.py / prepare_pix3d.py (e.g. inputRGB128)
def loadInput(opt,pathFormat):
	size = "" if opt.inH==64 else str(opt.inH)
	assert not (opt.inputDepth and size),"depth channels exist for 64 px inputs only"
	rgb = np.load(pathFormat.format(opt.category,"RGB"+size))/255.0
	return np.concatenate([rgb,np.load(pathFormat.format(opt.category,"DM"))/255.0],axis=-1) if opt.inputDepth else rgb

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
		inputImage: data["image_in"][modelIdx,angleIdx],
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
