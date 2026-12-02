# YOLOv9-E2E-SAHI

**YOLOv9-E2E** (NMS-free, from [LibreYOLO](https://github.com/LibreYOLO/libreyolo)) inference on large images with
the **SAHI** method (Slicing Aided Hyper Inference), running on [MNN](https://github.com/alibaba/MNN) with a **CUDA**
or **Vulkan** backend (one per build), or on the CPU.

YOLOv9-E2E adds a one-to-one head to YOLOv9 that predicts one box per object, so no NMS is needed inside a slice;
detections are picked as LibreYOLO does (top-K over all anchor × class scores). Same program layout, inputs and
outputs as the `mnn` branch of [yolov9-sahi](https://github.com/detu/yolov9-sahi/tree/mnn).

You only need the model's **.onnx** file. On first use it is converted to MNN's format (`model.mnn`, next to the
`.onnx`) by MNN's own converter, which is built together with the program.

## How it works

1. **Slicing** – the image is cut into overlapping slices of the model's input size (default 640×640, 20 % overlap;
   the last slice in each row/column is moved back so it ends at the image border). With `--full`, the whole image is
   added as one more region so large objects are found too.
2. **Preprocessing** – each region is letterboxed as YOLOv9 expects: bilinear resize (as OpenCV `INTER_LINEAR`),
   gray (114) padding, centred (or top-left for LibreYOLO-trained checkpoints, from the model's metadata), RGB
   scaled to 0–1.
3. **Inference** – regions are run in batches (`--batch`, default 8) on the selected MNN backend.
4. **NMS-free selection** – per region, as `libreyolo.postprocess.yolo9_e2e`: the top `--max-det` (default 300)
   scores over all anchor × class pairs, kept if above `--conf`. No NMS (the one-to-one head gives one box per
   object).
5. **Merging across slices** – as in the SAHI library: greedy non-maximum *merging* (NMM) with the IOS metric
   (intersection over the smaller box), so an object cut by a slice edge becomes one box again. `--merge nms` and
   `--match iou` give plain NMS instead. `--merge none` skips this step, so nothing is suppressed or merged anywhere:
   every slice's detections are kept as they are (duplicates along slice borders unless `--overlap 0`).

Preprocessing, decoding and un-letterboxing are parallelised with OpenMP; the next image is decoded and the previous
result is drawn and saved in the background.

## Model

The model is LibreYOLO's YOLOv9-E2E (MIT license), e.g. size **s** (`LibreYOLO9E2Es`), exported to ONNX with a
dynamic batch size, so several slices run per call:

```bash
pip install libreyolo
libreyolo export --model LibreYOLO9E2Es.pt --format onnx --imgsz 640 --dynamic   # or your own trained checkpoint
```

The class names, input size, box format and letterbox placement are read from the ONNX file's metadata (also when
you pass the converted `.mnn` and the `.onnx` of the same name is next to it). LibreYOLO's YOLOv9-E2E outputs (from
its one-to-one head) one `(4 + classes) × anchors` tensor: `x1, y1, x2, y2` in input pixels, then sigmoid class scores.

Without LibreYOLO metadata, the box format (`x1,y1,x2,y2` or centre/width/height) is detected from the model's
output, the image is centred, and class names come from `--names`. `--box`, `--pad`, `--in` and `--out` override
the detection. A model exported with a fixed batch of 1 still works, one slice per run.

## Requirements

- CMake ≥ 3.18, a C++17 compiler, OpenCV (core, imgproc, imgcodecs), OpenMP
- **CUDA backend:** the CUDA toolkit (`nvcc`). cuDNN is **not** needed.
- **Vulkan backend:** nothing at build time (MNN ships its own Vulkan headers); a Vulkan driver at run time.

```bash
sudo apt install build-essential cmake libopencv-dev
```

## Build

```bash
git clone --recursive https://github.com/detu/YOLOv9-E2E-SAHI.git
cd YOLOv9-E2E-SAHI
# (already cloned without --recursive?  git submodule update --init)

# CUDA (+ CPU), the default
cmake -B build
cmake --build build -j 2

# or Vulkan (+ CPU)
cmake -B build-vulkan -DYOLOV9_VULKAN=ON
cmake --build build-vulkan -j 2

# or CPU only
cmake -B build-cpu -DYOLOV9_CUDA=OFF
```

Only **one** GPU backend can be built: `YOLOV9_CUDA` and `YOLOV9_VULKAN` cannot both be `ON` (CMake stops with an
error; turning Vulkan on switches the CUDA default off). The CPU backend is always included, so `--backend cpu`
works in every build. Use a separate build directory per backend. Builds are Release by default.

The MNN submodule (pinned at 3.6.2) is configured and built automatically, including `MNNConvert`. The first build
takes a while; on machines with little RAM keep `-j` low (`-j 2`) — an out-of-memory kill shows up as
`Error 137` / `Killed`.

| CMake option | Default | Meaning |
|---|---|---|
| `YOLOV9_CUDA` | `ON` | Build MNN's CUDA backend |
| `YOLOV9_VULKAN` | `OFF` | Build MNN's Vulkan backend |
| `YOLOV9_CUDA_ARCH` | *(nvidia-smi)* | GPU compute capability to compile for, e.g. `8.9` (RTX 40xx / RTX Ada laptop GPUs), `8.6` (RTX 30xx), `12.0` (RTX 50xx) |
| `YOLOV9_CUDA_NATIVE_ARCH` | `ON` | Compile the CUDA kernels only for that one GPU (much faster build) |
| `YOLOV9_NVCC` | *(search)* | Path to `nvcc` |

`nvcc` is searched on `PATH`, in `$CUDA_HOME`, `$CUDA_PATH`, `/usr/local/cuda` and `/usr/local/cuda-*` (newest
first), so it does not need to be on `PATH` (common on WSL2).

## Usage

```bash
./build/yolov9_e2e_sahi <model.onnx|model.mnn> <image|dir> [<image|dir> ...] [options]
```

```bash
# One image -> output.jpg
./build/yolov9_e2e_sahi models/LibreYOLO9E2Es.onnx big_image.jpg

# A folder (recursively) -> out/<name>_det.jpg, plus all detections as CSV
./build/yolov9_e2e_sahi models/LibreYOLO9E2Es.onnx images/ -r -o out --csv detections.csv

# Vulkan build, whole image as an extra region, own class names
./build-vulkan/yolov9_e2e_sahi models/LibreYOLO9E2Es.onnx images/ --full -n classes.txt
```

The model is loaded once and every image is processed with it. `.png` inputs are converted to JPEG (in memory,
quality 95) before detection, and their outputs are saved as `<name>_det.jpg`. Output boxes are drawn with a label (class name and
score), colored per class: each class id always gets the same color, and the label text switches between black and
white for readability.

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `output.jpg` / `output/` | Output file (one image) or directory (several images) |
| `--csv <file>` | | Write all detections (`image,class_id,class_name,score,x1,y1,x2,y2`) |
| `-n, --names <file>` | model metadata | Class names, one per line: line 1 = class 0, line 2 = class 1, … |
| `-r, --recursive` | | Scan directories recursively |
| `-d, --backend` | `auto` | `cuda` or `vulkan` (whichever was built), or `cpu`; `auto` = the GPU backend if it works here, else CPU |
| `--precision` | `normal` | `normal`, `high`, or `low` (fp16 where the backend supports it) |
| `-b, --batch` | `8` | Regions per inference run (models exported with a fixed batch fall back to 1) |
| `-t, --threads` | all cores | CPU backend threads and pre/post-processing threads |
| `--fp16` | | Convert the `.onnx` with fp16 weights (`model.fp16.mnn`) |
| `--reconvert` | | Convert again even if the `.mnn` is up to date |
| `-s, --size` | model | Model input size |
| `--slice` | input size | Slice size |
| `--overlap` | `0.2` | Slice overlap ratio |
| `--full` | | Also detect on the whole image |
| `--conf` | `0.25` | Confidence threshold (kept if score > conf) |
| `--max-det` | `300` | Detections kept per region (top-K over anchor × class scores; no NMS) |
| `--merge` | `nmm` | Cross-slice merging: `nmm` (merge boxes), `nms` (keep the best) or `none` (no merging) |
| `--match` | `ios` | Overlap metric for merging: `ios` or `iou` |
| `--match-thresh` | `0.5` | Overlap above which boxes are merged |
| `--preprocess` | metadata / `yolo` | `yolo` (RGB, 0–1, OpenCV-style bilinear resize) or `rtmdet` (BGR, mmdet mean/std) |
| `--pad` | metadata / `center` | Letterbox placement: `center` or `topleft` (LibreYOLO-trained checkpoints) |
| `--box` | metadata / detected | Box format of the output: `xyxy` or `cxcywh` |
| `--in`, `--out` | | Input / output tensor names |

## Merging and overlap

YOLOv9-E2E is NMS-free: inside one slice, the one-to-one head gives one box per object and nothing is suppressed.
Merging only concerns **different slices** that see the same object, which is what SAHI's slicing causes. How much
of that happens is set by `--overlap`, and what is done about it by `--merge`.

### `--overlap` – how far neighbouring slices overlap

Slices start every `slice × (1 − overlap)` pixels. With the default 640 px slices and `--overlap 0.2`, a new slice
starts every 512 px, so neighbouring slices share a 128 px band:

- An object up to about 128 px wide (or high) that lies on a slice border is still seen **whole** by one of the
  slices, so it is detected well; the neighbouring slice usually sees it too, or a cut-off part of it.
- Larger overlap (e.g. `0.3`) means more slices (slower) but whole views of larger objects at the borders;
  `--overlap 0` gives the fewest slices, but an object on a border is only ever seen cut in two.
- The last slice of each row and column is moved back so it ends exactly at the image border. It therefore overlaps
  the slice before it **even with `--overlap 0`**, unless the image size is a multiple of the slice size.
- `--full` adds the whole image as one more region; it overlaps every slice.

### `--merge` – what happens to boxes from different slices

| `--merge` | What it does | Use it when |
|---|---|---|
| `nmm` (default) | Boxes of the same class that overlap more than `--match-thresh` are **merged into one box** (their union), keeping the best score. Two halves of an object cut by a slice border become one box again. | Normal use, with any overlap. |
| `nms` | Of boxes of the same class that overlap more than `--match-thresh`, only the **best one is kept**; the others are dropped. | You prefer one model box as it is over a union of boxes. |
| `none` | Nothing is merged or dropped: every slice's detections are output as they are. | `--overlap 0`, checking the raw model output, or doing your own merging from the CSV. |

`--match` sets how overlap between two boxes is measured for `nmm` and `nms`:

- `ios` (default) – intersection over the **smaller** box. A fragment from a cut-off object lies almost entirely
  inside the full box from the next slice, so it scores close to 1 and is merged, even though the two boxes differ
  much in size.
- `iou` – intersection over union, as in ordinary NMS. A small fragment scores low against a large box, so fragments
  are often kept as extra boxes.

`--match-thresh` (default `0.5`) is the overlap above which two boxes count as the same object. Lower it if one
object still gives two boxes; raise it if separate objects that touch get merged into one.

### Suggested combinations

| Goal | Options |
|---|---|
| Best result on large images (default) | `--overlap 0.2 --merge nmm --match ios` |
| Large objects too | add `--full` |
| No suppression or merging anywhere | `--overlap 0 --merge none` (some duplicates remain where the last row/column overlaps, and with `--full`) |
| Fastest | `--overlap 0` with the default `--merge nmm` (fewest slices, border fragments still joined) |

## Troubleshooting

- **`nvcc not found`** – install the CUDA toolkit or pass `-DYOLOV9_NVCC=/usr/local/cuda/bin/nvcc`; or build the
  Vulkan backend instead: `-DYOLOV9_CUDA=OFF -DYOLOV9_VULKAN=ON`.
- **`Error generating file ... MNN_Cuda_Main_generated_*.cu.o`** – nvcc failed on one of MNN's CUDA files; the real
  message is a few lines above it (rebuild with `cmake --build build -j 1 2>&1 | tee build.log` to see it clearly).
  - `Unsupported gpu architecture 'compute_60'` (CUDA 13): the GPU architecture was not known while configuring.
    It is now read from `nvidia-smi`; otherwise pass it, e.g. `-DYOLOV9_CUDA_ARCH=8.9`, in a **new** build directory.
  - `cutlass/matrix.h: ... has no member named 'set_slice3x3'` (GCC 14 and newer): a typo in MNN's bundled CUTLASS
    that newer GCC rejects. Handled automatically (`-Wno-template-body` is passed to the host compiler).
  - `Killed` / `Error 137` / `cicc died`: out of memory; MNN's CUTLASS kernels are heavy to compile. Use `-j 1`.
- **`Warning: cuda backend not available here; MNN uses CPU`** – the CUDA driver/GPU is not visible (check
  `nvidia-smi`). Under WSL2, `/usr/lib/wsl/lib` must be on the library path.
- **Vulkan under WSL2** uses the Dozen (D3D12) driver, which works but is slower than CUDA.
- **Slower after a while on a laptop** – usually thermal/power throttling of the GPU; check with
  `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_throttle_reasons.active --format=csv -l 1`.

## License

MNN (the `MNN/` submodule) is licensed under Apache-2.0. YOLOv9-E2E models from LibreYOLO are MIT-licensed.
