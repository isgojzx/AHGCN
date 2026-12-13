# AHGCN

## Abstract
Micro-expressions serve as a crucial means of revealing genuine concealed human emotions. However, the subtle deformations of local facial muscles involved in micro-expressions are closely associated with global facial information, making it challenging to capture cross-scale dependencies between local and global information, while the scarcity of samples further hinders the learning of discriminative facial features. In this paper, we propose a novel Micro-Expression Recognition (MER) approach based on Adaptive Heterogeneous Graph Convolutional Network (AHGCN). Firstly, to address the issue of sample scarcity, an apex-anchored video resampling mechanism is designed to generate enriched micro-expression samples. Subsequently, a heterogeneous facial graph is constructed with landmark, region and global nodes representing three different spatial scales and semantic levels of facial information. To model cross-scale dependencies, four types of edges are defined to connect these nodes. The AHGCN propagates information between landmarks and the global node through region nodes. It updates edge weights with different strategies, depending on whether an edge connects nodes of the same scale or different scales, and it dynamically selects the edges between landmark nodes according to these weights. Experimental results demonstrate that the proposed model outperforms existing methods.

## Project Structure
```
├── prepare_dataset.py
├── train-test.py
├── model/
│   └── model.py
├── utils/
│   └── dataset_loader.py
├── splits/
└── data/
```

## Installation
```
pip install torch torchvision numpy opencv-python dlib pandas openpyxl tqdm scikit-learn
```

## Training and test

```
python prepare_dataset.py
python train-test.py
```
