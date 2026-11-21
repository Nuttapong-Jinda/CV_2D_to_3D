# Phase 1: original vs resnet under one protocol (pretrain 50k + finetune 10k), one run per seed per arch.
# usage: bash scripts/run-phase1.sh 1 2 3            (both archs for seeds 1-3)
#        ONLY=original bash scripts/run-phase1.sh 1 2 (one arch only, e.g. the noise pilot)
# Odd seeds run original first, even seeds resnet first, so slow drift (heat, other load) hits both archs alike.
# Keeps only the final checkpoints: a resnet checkpoint is ~1.3GB.
GROUP=p1
mkdir -p results_$GROUP
# fingerprint of the code instead of a git hash: works with uncommitted changes and without git (WSL)
echo "$(date '+%F %T') code $(cat *.py | sha1sum | cut -c1-12), seeds: $*, only: ${ONLY:-both}" >> results_$GROUP/run_log.txt
for SEED in "$@"; do
	if [ -n "$ONLY" ]; then ARCHS=$ONLY
	elif [ $((SEED % 2)) -eq 1 ]; then ARCHS="original resnet"
	else ARCHS="resnet original"; fi
	for ARCH in $ARCHS; do
		M=${ARCH:0:4}-s$SEED
		python pretrain.py --group=$GROUP --model=$M-pre --arch=$ARCH --lr=1e-2 --toIt=50000 --seed=$SEED || exit 1
		python train.py --group=$GROUP --model=$M-ft --arch=$ARCH --load=$M-pre_it50000 --lr=1e-5 --toIt=10000 --seed=$SEED || exit 1
		python evaluate_metrics.py --group=$GROUP --arch=$ARCH --load=$M-ft_it10000 --note="phase1 $ARCH seed $SEED" || exit 1
		for it in 10000 20000 30000 40000; do rm -f models_$GROUP/$M-pre_it$it.ckpt.*; done
		for it in 2000 4000 6000 8000; do rm -f models_$GROUP/$M-ft_it$it.ckpt.*; done
		echo "$(date '+%F %T') done $M" >> results_$GROUP/run_log.txt
	done
done
