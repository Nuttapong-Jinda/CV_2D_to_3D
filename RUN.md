# วิธีรัน: ภาพถ่าย 1 ภาพ → point cloud 3 มิติ

`reconstruct.py` รับภาพถ่ายเฟอร์นิเจอร์ (เก้าอี้ โต๊ะ โซฟา ตู้) ที่มีพื้นหลังได้ แล้วทำ 4 ขั้นตามลำดับ:
1. หาวัตถุด้วย Grounding DINO
2. เดาหมวดด้วย SigLIP
3. ตัดพื้นหลังด้วย BiRefNet
4. สร้าง point cloud ไฟล์ `.ply`

ไม่ต้องวาดกรอบหรือบอกหมวดเอง

## 1. สิ่งที่ต้องมี

- Linux หรือ WSL2 และ Python 3.12
- ทดสอบแล้วบน RTX 4060 Laptop 8 GB ส่วน CPU อย่างเดียวก็รันได้ แต่ช้ากว่า
- **ไฟล์โมเดล 2 ตัว** ไม่ได้อยู่ใน git ต้องขอจากเจ้าของ repo แล้ววางไว้ที่ `models_p1/` ใช้เฉพาะ `.data-*` กับ `.index` ส่วน `.meta` ไม่ต้องใช้

  | ใช้กับ | ไฟล์ | ขนาด |
  |---|---|---|
  | เก้าอี้ | `resn-128g100k-cd1e7aug-s1-ft_it10000.ckpt.data-00000-of-00001` + `.index` | ~1.3 GB |
  | หมวดอื่น | `resn-4cat100k-cd1e7aug-s1-ft_it10000.ckpt.data-00000-of-00001` + `.index` | ~1.3 GB |

- **License:** โมเดลเทรนจาก ShapeNet จึงใช้ได้เฉพาะงานที่ไม่ใช่เชิงพาณิชย์ (วิจัย/การศึกษา/demo ฟรี) ส่วนโมเดลที่โหลดมาใช้ (Grounding DINO, SigLIP, BiRefNet) เป็น Apache-2.0 / MIT

## 2. ติดตั้ง

ต้องแยก Python เป็น 2 env เพราะ cuDNN ของ torch ชนกับของ TensorFlow `reconstruct.py` จะเรียกตัวหาวัตถุเป็น process แยกเอง

```bash
python3.12 -m venv ~/pcg                         # env หลัก: TensorFlow + rembg
~/pcg/bin/pip install -r requirements.txt
python3.12 -m venv ~/depth                       # env ตัวหาวัตถุ: torch + transformers
~/depth/bin/pip install -r requirements-detector.txt
```

ต้องบอก TensorFlow ว่า CUDA อยู่ที่ไหน โดยเพิ่มบรรทัดนี้ท้ายไฟล์ `~/pcg/bin/activate`:

```bash
export LD_LIBRARY_PATH=$(ls -d "$VIRTUAL_ENV"/lib/python3.12/site-packages/nvidia/*/lib | paste -sd:)
```

ตรวจว่าเห็น GPU (ต้องได้ list ที่ไม่ว่าง):

```bash
source ~/pcg/bin/activate
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

ถ้าไม่มี GPU ให้ใช้ตัว CPU แทน 3 ตัวนี้:
- `tensorflow` แทน `tensorflow[and-cuda]`
- `onnxruntime` แทน `onnxruntime-gpu`
- torch รุ่น CPU จาก pytorch.org

## 3. รัน

```bash
source ~/pcg/bin/activate
cd 3D-point-cloud-generation
python reconstruct.py photo.jpg
```

ตอนรันครั้งแรกต้องต่อเน็ต เพราะจะโหลด Grounding DINO tiny กับ SigLIP จาก Hugging Face และ BiRefNet ผ่าน rembg

**ไฟล์ที่ได้** (อยู่โฟลเดอร์เดียวกับภาพ หรือใน `--outDir`):
- `photo.ply`: point cloud แกน y ชี้ขึ้น วัตถุหันไปทาง +x ขนาดประมาณ 1 (ไม่มีขนาดจริง ไม่มีสี)
- `photo_input.png`: ภาพหลังตัดพื้นหลังที่โมเดลเห็นจริง ถ้าผลออกมาแย่ ให้ดูไฟล์นี้ก่อน
- `photo.obj`: ได้เมื่อใส่ `--mesh`

**ตัวเลือก**

| ตัวเลือก | ทำอะไร |
|---|---|
| `--outDir=out/` | เขียนผลไว้ที่โฟลเดอร์นี้ |
| `--mesh` | ทำผิวปิด `.obj` จาก cloud เพิ่ม (~0.3 วินาที) |
| `--category=chair` | บังคับหมวด ไม่ให้เดาเอง |
| `--noBox` | ตัดพื้นหลังทั้งภาพ ไม่หาวัตถุก่อน |
| `--dropJump=0.05` | ตัดจุดฟุ้ง 5% (ภาพเก้าอี้ Pix3D แบบใช้งานจริง: F@1% +0.010, acc −4.7%) |
| `--boxPython=/path/to/python` | ถ้า env ตัวหาวัตถุไม่ได้อยู่ที่ `~/depth` |

- ใส่หลายภาพในคำสั่งเดียวได้ (`python reconstruct.py a.jpg b.jpg`) จะโหลดโมเดลครั้งเดียว เลยเร็วกว่ารันทีละภาพ
- ภาพ PNG ที่พื้นหลังโปร่งใสอยู่แล้ว จะใช้ alpha เป็น mask ทันที ข้ามการหาวัตถุและตัดพื้นหลัง
- สคริปต์พิมพ์เวลาของแต่ละขั้นออกมาให้ดู

## 4. ถ้าจะทำเป็นหน้า demo

- `reconstruct.py` โหลดโมเดลทั้งหมดใหม่ทุกครั้งที่รัน ถ้าทำหน้าเว็บ (เช่น Gradio) ควรโหลดครั้งเดียวแล้วเปิดค้างไว้ ได้แก่ TF session กับ rembg session ส่วนตัวหาวัตถุตอนนี้เป็น process แยก
- ควรแสดง `_input.png` คู่กับผล 3 มิติ ผู้ใช้จะได้เห็นว่าตัดพื้นหลังถูกไหม
- ตัวแสดงผล 3 มิติบางตัวอาจไม่แสดง `.ply` แบบจุด ถ้าเป็นแบบนั้นให้ใช้ `--mesh` แล้วแสดง `.obj` แทน
- **ความแม่นที่คาดได้:** วัดเป็น F@1% บนภาพถ่าย Pix3D แบบใช้งานจริง (สูง = ดี)

  | เก้าอี้ | โต๊ะ | โซฟา | ตู้ |
  |---|---|---|---|
  | 0.472 | 0.436 | 0.400 | 0.285 |

- **ภาพที่มักพลาด:**
  - มีเฟอร์นิเจอร์หลายชิ้น หรือเป็นภาพแคตตาล็อก (ตัดพื้นหลังผิดชิ้น)
  - ถ่ายจากมุมต่ำมาก
  - ภาพลายเส้น ของขาวบนพื้นขาว กระจก
