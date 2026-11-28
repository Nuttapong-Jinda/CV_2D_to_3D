# automatic object choice for busy photos, tuned on the 300 non-chair Pix3D photos (tables, desks, sofas; never the chair test set):
# detector boxes -> pick_box.py rule -> rembg (birefnet-general-fp16) only inside the picked box (crop mode), for a few paddings
# gtbox = the Pix3D GT bbox: the ceiling for any detector, and a stand-in for a box the user draws
# usage (Windows): MSYS_NO_PATHCONV=1 wsl -d Debian -- bash /mnt/d/CV_Proj/3D-point-cloud-generation/scripts/run-automask-dev.sh rtdetr owlv2 ...
cd /mnt/d/CV_Proj/3D-point-cloud-generation
MM=birefnet-general-fp16
for D in "$@"; do
	[ -f data/pix3d_boxes/${D}_select.json ] || [ $D = gtbox ] || env -u LD_LIBRARY_PATH ~/depth/bin/python -I prepare_boxes.py data/pix3d_download $D select 2>&1 | grep -E "photos|Error|Traceback"
	[ $D = gtbox ] || ~/depth/bin/python -I pick_box.py data/pix3d_download data/pix3d_boxes/${D}_select.json | tail -3
done
source ~/pcg/bin/activate
for D in "$@"; do
	for P in 0.05 0.1 0.2; do
		python prepare_masks.py data/pix3d_download $MM select --boxes=data/pix3d_boxes/${D}_select.json --pad=$P 2>&1 | grep -E "^\{|Error|Traceback"
	done
done
echo AUTOMASK_DEV_DONE
