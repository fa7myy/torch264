# Credits and licenses

The [MIT license](LICENSE) covers the original torch264 code and digit
model. Training generates the weights locally. Third-party materials retain
their own terms.

## Data and models

* E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten
  Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository,
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo
  downloads the original archive, verifies its SHA-256, normalizes pixel
  counts by 16 and trains on the official training split.
* Dmitry Hrybov's [DINO.mp4](https://github.com/dimentary/dino-mp4/tree/85f383ee52c3c075e0fc0847bf01b65906d5f1e6)
  inspired the six-image layout. The optional [comparison](RESULTS.md#dinomp4) uses
  his compiler and runner from a separate checkout. The student was
  distilled from Meta DINOv3. See the [DINOv3 license](https://github.com/dimentary/dino-mp4/blob/85f383ee52c3c075e0fc0847bf01b65906d5f1e6/DINO-LICENSE.md)
  and [media credits](https://github.com/dimentary/dino-mp4/blob/85f383ee52c3c075e0fc0847bf01b65906d5f1e6/CREDITS.md).
  That revision has no separate general code license. No upstream source,
  media, weights or generated model files are included. Check the applicable
  terms before redistributing any of them.
* The optional MobileNetV2 experiment loads [torchvision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html)
  trained on ImageNet and [scikit-image samples](https://scikit-image.org/docs/stable/api/skimage.data.html).
  Check the model, dataset and individual image terms before reuse.
  The repository includes neither the weights nor the images.

## External software

| Component | Use | License |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE) | Training, FX tracing and verification | BSD-3-Clause and bundled notices |
| [NumPy](https://github.com/numpy/numpy/blob/v2.3.5/LICENSE.txt) | Array operations | BSD-3-Clause and bundled notices |
| [FFmpeg](https://ffmpeg.org/legal.html) | External decoder process | LGPL or GPL, depending on build |
| [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) | Optional model import | Apache-2.0 |
| [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) | Optional MobileNetV2 | BSD-3-Clause |
| [scikit-image](https://github.com/scikit-image/scikit-image/blob/main/LICENSE.txt) | Optional sample loader | BSD and bundled notices |
| [libva](https://github.com/intel/libva/blob/master/COPYING) | Optional VA-API runtime | MIT-style |

Install these separately. Codec patent rights and device drivers have their own terms.
