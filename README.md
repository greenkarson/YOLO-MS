## 模型推理

``` bash
python demo/image_demo.py demo/demo.jpg configs/yoloms/yoloms-xs_syncbn_fast_8xb32-300e_coco.py YOLO-MS/yoloms-xs_syncbn_fast_8xb32-300e_coco-9643af25-ba69c092.pth
```

mmdeploy部署
``` bash
python tools/deploy.py /mnt/quedoulin/github_code/YOLO-MS/mmyolo/configs/deployment/detection_onnxruntime_static.py \
    /mnt/quedoulin/github_code/YOLO-MS/mmyolo/configs/yoloms/yoloms-xs_syncbn_fast_8xb32-300e_coco.py \
    /mnt/quedoulin/github_code/YOLO-MS/yoloms-xs_syncbn_fast_8xb32-300e_coco-9643af25-ba69c092.pth \
    /mnt/quedoulin/github_code/YOLO-MS/mmyolo/demo/demo.jpg\
    --work-dir yoloms_output \
    --device cuda \
    --dump-info
```
