# Bundled models

All run locally (onnxruntime / OpenCV); no internet connection is used.

- `mobilenetv2-12.onnx`: MobileNetV2 image classifier (ImageNet, 1000 classes), from the ONNX Model Zoo
  (https://github.com/onnx/models, validated/vision/classification/mobilenet), Apache License 2.0.
  RAW Sorter groups its classes into kinds of photo (`classify.py`). Its 1280 image features (the input of
  the classifier layer) were added as a second output, `472`, without changing the weights: they are the
  fingerprint used to learn subject types such as aircraft (`names.py`).
- `face_detection_yunet_2023mar.onnx`: YuNet face detector, from the OpenCV Zoo
  (https://github.com/opencv/opencv_zoo, models/face_detection_yunet), MIT License.
- `face_recognition_sface_2021dec.onnx`: SFace face recognition, from the OpenCV Zoo
  (models/face_recognition_sface), Apache License 2.0. Turns a face into a fingerprint, used to learn
  who is who from the names you give.
