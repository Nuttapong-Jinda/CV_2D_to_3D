import numpy as np
import imageio, scipy.io
from scipy.spatial import cKDTree
import time,os,sys
import threading
import util

print(util.toYellow("======================================================="))
print(util.toYellow("train.py (train with joint 2D optimization with novel viewpoints)"))
print(util.toYellow("======================================================="))

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import data,graph,transform
import options

print(util.toMagenta("setting configurations..."))
opt = options.set(training=True)

# create directories for model output
util.mkdir("models_{0}".format(opt.group))

print(util.toMagenta("building graph..."))
tf.reset_default_graph()
if opt.seed is not None: tf.set_random_seed(opt.seed)
# build graph
with tf.device("/gpu:0"):
	# ------ define input data ------
	inputImage = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.inH,opt.inW,opt.inC])
	renderTrans = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,4])
	depthGT = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,opt.H,opt.W,1])
	maskGT = tf.placeholder(tf.float32,shape=[opt.batchSize,opt.novelN,opt.H,opt.W,1])
	PH = [inputImage,renderTrans,depthGT,maskGT]
	# ------ build encoder-decoder ------
	encoder = graph.encoder if opt.arch=="original" else \
			  graph.encoder_resnet if opt.arch=="resnet" else None
	decoder = graph.decoder if opt.arch=="original" else \
			  graph.decoder_resnet if opt.arch=="resnet" else None
	latent = encoder(opt,inputImage)
	XYZ,maskLogit = decoder(opt,latent) # [B,H,W,3V],[B,H,W,V]
	mask = tf.cast(maskLogit>0, tf.float32)
	# ------ build transformer ------
	fuseTrans = tf.nn.l2_normalize(opt.fuseTrans,axis=1)
	XYZid,ML = transform.fuse3D(opt,XYZ,maskLogit,fuseTrans) # [B,1,VHW]
	newDepth,newMaskLogit,collision = transform.render2D(opt,XYZid,ML,renderTrans) # [B,N,H,W,1]
	# ------ define loss ------
	loss_depth = graph.masked_l1_loss(newDepth-depthGT,tf.equal(collision,1))/(opt.batchSize*opt.novelN)
	loss_mask = graph.cross_entropy_loss(newMaskLogit,maskGT)/(opt.batchSize*opt.novelN)
	loss = loss_mask+opt.lambdaDepth*loss_depth
	# 3D Chamfer loss against GT surface points (prepare_points.py): the novel-view losses above never reach points
	# hidden behind the nearest surface, nor parts where no point lands at all
	loss_CD = tf.constant(0.0)
	if opt.lambdaCD>0:
		CD_N = 2048 # points per side; the distance matrix is [B,CD_N,CD_N]
		pointsGT = tf.placeholder(tf.float32,shape=[opt.batchSize,CD_N,3])
		PH.append(pointsGT)
		visible = tf.cast(ML[:,0]>0,tf.float32) # [B,VHW]
		idx = tf.math.top_k(tf.random.uniform(tf.shape(visible))+2*visible,CD_N).indices # random visible points first
		P = tf.gather(tf.transpose(XYZid,[0,2,1]),idx,batch_dims=1) # [B,CD_N,3]
		ml = tf.gather(ML[:,0],idx,batch_dims=1) # [B,CD_N]
		vis = tf.cast(ml>0,tf.float32) # 0 only when a chair has fewer than CD_N visible points
		D = tf.maximum(tf.reduce_sum(P**2,2)[:,:,None]+tf.reduce_sum(pointsGT**2,2)[:,None,:]
					   -2*tf.matmul(P,pointsGT,transpose_b=True),0) # squared distances
		distPred = tf.sqrt(tf.reduce_min(D,2)+1e-10) # pred -> GT (haze)
		distGT = tf.sqrt(tf.reduce_min(D+1e3*(1-vis)[:,:,None],1)+1e-10) # GT -> visible pred (missing parts)
		w = tf.sigmoid(ml)*vis # weighting by the mask also lowers the mask logit of far-off points
		loss_CD = tf.reduce_mean(tf.reduce_sum(w*distPred,1)/(tf.reduce_sum(w,1)+1e-8))+tf.reduce_mean(distGT)
		loss += opt.lambdaCD*loss_CD
	# ------ optimizer ------
	lr_PH = tf.placeholder(tf.float32,shape=[])
	optim = tf.train.AdamOptimizer(learning_rate=lr_PH).minimize(loss)
	# ------ generate summaries ------
	summaryImage = [util.imageSummary(opt,"image_RGB",inputImage[:,:,:,:3],opt.inH,opt.inW),
					util.imageSummary(opt,"image_depth/pred",((1-newDepth)*tf.cast(tf.equal(collision,1), tf.float32))[:,0,:,:,0:1],opt.H,opt.W),
					util.imageSummary(opt,"image_depth/GT",(1-depthGT)[:,0,:,:,0:1],opt.H,opt.W),
					util.imageSummary(opt,"image_mask/new",tf.sigmoid(newMaskLogit[:,0,:,:,0:1]),opt.H,opt.W),
					util.imageSummary(opt,"image_mask",tf.sigmoid(maskLogit[:,:,:,0:1]),opt.outH,opt.outW),
					util.imageSummary(opt,"image_mask/GT",maskGT[:,0,:,:,0:1],opt.H,opt.W)]
	summaryImage = tf.summary.merge(summaryImage)
	summaryLoss = [tf.summary.scalar("loss_total",loss),
				   tf.summary.scalar("loss_mask",loss_mask),
				   tf.summary.scalar("loss_depth",loss_depth),
				   tf.summary.scalar("loss_CD",loss_CD)]
	summaryLoss = tf.summary.merge(summaryLoss)

# load data
print(util.toMagenta("loading dataset..."))
dataloader = data.Loader(opt)
dataloader.loadChunk(opt)

# prepare model saver/summary writer
saver = tf.train.Saver()
summaryWriter = tf.summary.FileWriter("summary_{0}/{1}".format(opt.group,opt.model))

print(util.toYellow("======= TRAINING START ======="))
timeStart = time.time()
# start session
tfConfig = tf.ConfigProto(allow_soft_placement=True)
tfConfig.gpu_options.allow_growth = True
with tf.Session(config=tfConfig) as sess:
	sess.run(tf.global_variables_initializer())
	if opt.fromIt!=0:
		util.restoreModelFromIt(opt,sess,saver,opt.fromIt)
		print(util.toMagenta("resuming from iteration {0}...".format(opt.fromIt)))
	elif opt.load:
		util.restoreModel(opt,sess,saver)
		print(util.toMagenta("loading pretrained ({0}) to fine-tune...".format(opt.load)))
		summaryWriter.add_graph(sess.graph)
	print(util.toMagenta("start training..."))

	chunkResumeN,chunkMaxN = opt.fromIt//opt.itPerChunk,opt.toIt//opt.itPerChunk
	# training loop
	for c in range(chunkResumeN,chunkMaxN):
		dataloader.shipChunk()
		dataloader.thread = threading.Thread(target=dataloader.loadChunk,args=[opt])
		dataloader.thread.start()
		for i in range(c*opt.itPerChunk,(c+1)*opt.itPerChunk):
			lr = opt.lr*opt.lrDecay**(i//opt.lrStep)
			# make training batch
			batch = data.makeBatch(opt,dataloader,PH)
			batch[lr_PH] = lr
			if opt.lambdaCD>0 and i==opt.fromIt: # self-check: the Chamfer loss matches a KD-tree computation
				p,m,cd = sess.run([P,ml,loss_CD],feed_dict=batch)
				ref = []
				for b,g in enumerate(batch[pointsGT]):
					v = m[b]>0; w = 1/(1+np.exp(-m[b][v]))
					ref.append((w*cKDTree(g).query(p[b][v])[0]).sum()/w.sum()+cKDTree(p[b][v]).query(g)[0].mean())
				assert np.isclose(cd,np.mean(ref),rtol=1e-3),"Chamfer loss {0} vs KD-tree {1}".format(cd,np.mean(ref))
				print(util.toMagenta("Chamfer self-check passed ({0:.4f})".format(cd)))
			# run one step
			runList = [optim,loss,loss_depth,loss_mask,loss_CD]
			_,l,ld,lm,lc = sess.run(runList,feed_dict=batch)
			if (i+1)%20==0:
				print(("it. {0}/{1}, lr={2}, loss={4} ({5},{6}), time={3}"+(", CD={0:.4f}".format(lc) if opt.lambdaCD>0 else ""))
					.format(util.toCyan("{0}".format(i+1)),
							opt.toIt,
							util.toYellow("{0:.0e}".format(lr)),
							util.toGreen("{0:.2f}".format(time.time()-timeStart)),
							util.toRed("{0:.2f}".format(l)),
							util.toRed("{0:.2f}".format(ld)),
							util.toRed("{0:.2f}".format(lm))))
			if (i+1)%100==0:
				summaryWriter.add_summary(sess.run(summaryLoss,feed_dict=batch),i+1)
			if (i+1)%500==0:
				summaryWriter.add_summary(sess.run(summaryImage,feed_dict=batch),i+1)
			if (i+1)%2000==0:
				util.saveModel(opt,sess,saver,i+1)
				print(util.toGreen("model saved: {0}/{1}, it.{2}".format(opt.group,opt.model,i+1)))
		dataloader.thread.join()

print(util.toYellow("======= TRAINING DONE ======="))
