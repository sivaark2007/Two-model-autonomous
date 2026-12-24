# Fine-tuned TwinLiteNet+ Small (KCT campus) — deployment notes

Built 2026-12-12 on the laptop. **No TensorRT engine was built here**: build it on the Jetson Orin Nano.

## Files
| File | What |
|---|---|
| `twinlitenetplus_small_kct_640x384.onnx` | ONNX, opset 17, static batch 1 (545 KB) |
| `twinlitenetplus_small_kct_640x384.json` | export check report (sha256, I/O, op list, ONNX Runtime vs PyTorch) |
| `twinlitenetplus_small_kct_best.pth` | PyTorch checkpoint (EMA weights, `ema_state_dict`), for retraining / re-export |

Architecture: official TwinLiteNet+ (`chequanghuy/TwinLiteNetPlus`, config `small`, 121,552 parameters),
fine-tuned from the authors' `small.pth`. Selected epoch 1 by validation score; lane Tversky alpha 0.5.

## Input / output (different from the old TwinLiteNet!)
Old TwinLiteNet: plain resize 1280×720 → 640×360, outputs 1×2×360×640.
New model:

**Input** `images`: float32 `1×3×384×640`
1. ZED left image, BGR 1280×720 → convert to **RGB**
2. resize to **640×360** (bilinear)
3. pad **12 rows top and 12 rows bottom** with value **114** → 640×384
4. divide by **255** (no mean/std normalisation), layout NCHW

**Outputs** `drivable`, `lanes`: float32 `1×2×384×640` **logits** (channel 1 = drivable / lane)
1. mask = argmax over channel (same as softmax[:,1] > 0.5)
2. take rows **12..371** (drop the padding) → 360×640
3. resize to 1280×720 (nearest for masks, or bilinear on probabilities then threshold)

ONNX Runtime vs PyTorch on the 15 test images: max |logit difference| 0.00017, mask agreement ≥ 99.9996 %.
Ops: Add, AveragePool, BatchNormalization, Concat, Constant, ConstantOfShape, Conv, ConvTranspose, Expand,
MatMul, Mul, PRelu, Reshape, Sigmoid, Softmax, Tile, Transpose, Unsqueeze (all supported by TensorRT).

## On the Jetson (you run this there)
```
/usr/src/tensorrt/bin/trtexec --onnx=twinlitenetplus_small_kct_640x384.onnx --saveEngine=twinlitenetplus_small_kct_fp16.engine --fp16
```
Then in your ROS 2 node: swap the engine path, change the preprocessing to the letterbox above, read
the outputs by name (`drivable`, `lanes`), and crop rows 12..371. Compare FPS with the old engine.
After building, check the FP16 engine against this ONNX on a few saved frames (masks should match closely).

## Test results (15 held-out test images, never used in training)
| Model | Drivable IoU | Lane F1 (3 px) | Lane precision | Lane recall | False-lane px / image | … on shadow images (6) |
|---|---|---|---|---|---|---|
| TwinLiteNet (current) | 0.861 | 0.276 | 0.209 | 0.406 | 1183 | 2534 |
| TwinLiteNet+ Small pretrained | 0.878 | 0.072 | 0.055 | 0.103 | 1195 | 2926 |
| **TwinLiteNet+ Small fine-tuned** | **0.918** | **0.622** | **0.649** | **0.597** | **462** | **447** |

## Limits — read before driving
* Only 100 annotated images (69 train / 15 val / 15 test) from 3 recordings on one day. The test set is small;
  numbers will move when more data is added.
* Labels: the user's first pass, corrected by a paint-detection rule plus Claude's visual review
  (`annotation_tool/claude_review.json`); not fully hand-verified pixel by pixel.
* This is a model-quality evaluation, **not a vehicle safety validation**. Test on the vehicle at low speed with
  a safety driver, in conditions not seen here (other times of day, rain, other campus roads).
