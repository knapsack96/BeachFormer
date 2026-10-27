# CoastFormer
Repository of the submitted paper "CoastFormer: AI-Driven Mapping of Anthropogenic Coastal Regions", data are available upon request via mailing the corresponding author.

The files are the following :
preprocessing:

-split_e_trasforma.py (deterministic split of data)
-converti_rle_yolo.py (conversion of LabelStudio format into ultralytics YOLO format)
-split_e_trasforma_100.py (split only for 100 meters frames of Capitolo beach)

Training and testing:

- bench_seg.py : training experiments on each single model (CoastFormer, U-Net, DeepLab-v3, SegFormer)
- train_fastsam.py : only fastsam training
- test.py : testing with generation of 4 frames
- eval_fastsam : testing on fastsam with generation of 4 frames
- training_40vs100.py : training of altitude experiment (40 meters vs 100 meters on Capitolo beach)
- test_CP40_CP100.py : testing of altitude experiment
- dwatt_ablations.py : ablation study of CoastFormer
