# Phase 1: original vs resnet under one protocol (pretrain 50k + finetune 10k), one run per seed per arch.
# usage: bash scripts/run-phase1.sh 1 2 3            (both archs for seeds 1-3)
#        ONLY=original bash scripts/run-phase1.sh 1 2 (one arch only, e.g. the noise pilot)
#        TAG=-rgbd EXTRA=--inputDepth ONLY=original bash scripts/run-phase1.sh 1   (a variant: runs are named orig-rgbd-s1, ...)
# Each finished run is evaluated on ShapeNet and, if data/pix3d_chair exists, on the Pix3D real photos.
# Odd seeds run original first, even seeds resnet first, so slow drift (heat, other load) hits both archs alike.
# Keeps only the final checkpoints: a resnet checkpoint is ~1.3GB.
# Safe to re-run after a crash: finished runs are skipped, unfinished ones resume from their latest checkpoint.
GROUP=p1
latest() { # newest checkpoint iteration of model $1 among the iterations $2.. (0 if none)
	# shortcut: an .index file is taken as a complete checkpoint; if a restore fails, delete that checkpoint and re-run
	for it in "${@:2}"; do [ -f models_$GROUP/$1_it$it.ckpt.index ] && { echo $it; return; }; done; echo 0
}
mkdir -p results_$GROUP
# fingerprint of the code instead of a git hash: works with uncommitted changes and without git (WSL)
echo "$(date '+%F %T') code $(cat *.py | sha1sum | cut -c1-12), seeds: $*, only: ${ONLY:-both}, tag: ${TAG:-none}, extra: ${EXTRA:-none}" >> results_$GROUP/run_log.txt
for SEED in "$@"; do
	if [ -n "$ONLY" ]; then ARCHS=$ONLY
	elif [ $((SEED % 2)) -eq 1 ]; then ARCHS="original resnet"
	else ARCHS="resnet original"; fi
	for ARCH in $ARCHS; do
		M=${ARCH:0:4}$TAG-s$SEED
		[ -f results_$GROUP/metrics_$M-ft_it10000_1356.npz ] && continue # already evaluated
		P=$(latest $M-pre 50000 40000 30000 20000 10000)
		F=$(latest $M-ft 10000 8000 6000 4000 2000)
		if [ $P -gt 0 ] || [ $F -gt 0 ]; then echo "$(date '+%F %T') resume $M: pretrain from $P, finetune from $F" >> results_$GROUP/run_log.txt; fi
		if [ $P -lt 50000 ]; then
			python pretrain.py --group=$GROUP --model=$M-pre --arch=$ARCH --lr=1e-2 --fromIt=$P --toIt=50000 --seed=$SEED $EXTRA || exit 1
		fi
		if [ $F -lt 10000 ]; then
			python train.py --group=$GROUP --model=$M-ft --arch=$ARCH --load=$M-pre_it50000 --lr=1e-5 --fromIt=$F --toIt=10000 --seed=$SEED $EXTRA || exit 1
		fi
		if [ -d data/pix3d_chair ]; then
			python evaluate_metrics.py --group=$GROUP --arch=$ARCH --load=$M-ft_it10000 --pix3d --savePred --note="$ARCH$TAG seed $SEED, Pix3D real photos" $EXTRA || exit 1
		fi
		python evaluate_metrics.py --group=$GROUP --arch=$ARCH --load=$M-ft_it10000 --note="phase1 $ARCH$TAG seed $SEED" $EXTRA || exit 1
		for it in 10000 20000 30000 40000; do rm -f models_$GROUP/$M-pre_it$it.ckpt.*; done
		for it in 2000 4000 6000 8000; do rm -f models_$GROUP/$M-ft_it$it.ckpt.*; done
		echo "$(date '+%F %T') done $M" >> results_$GROUP/run_log.txt
	done
done
