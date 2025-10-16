# Readme for GPR Deep Learning Approach for In-field Tuber Detection and Yield Prediction

Hi Dr. Li and dear readers! We developed a Ground Penetrating Radar (GPR) based non-destructive sensing system combined with deep learn ing for in-field tuber detection and yield prediction. Using optimized GPR configurations and Yolov8 object detection al gorithms, the results demonstrated a 73% (mAP) for tuber detection. 
Here is our project link managed by Dr. Li : [Project_GPRai](https://vandalsuidaho-my.sharepoint.com/:f:/r/personal/liujunl_uidaho_edu/Documents/uidaho/PAIRlab/LabMembers/BenqiZhang/Benqi/Project_GPRai?csf=1&web=1&e=jprb7i)

# Data Collection
We collect data from Aberdeen, ID and Hermiston, OR. Both raw data and raw images are in the one drive link: [DataCollection](https://vandalsuidaho-my.sharepoint.com/:f:/r/personal/liujunl_uidaho_edu/Documents/uidaho/PAIRlab/LabMembers/BenqiZhang/Benqi/Project_GPRai/CVtuber/DataCollection?csf=1&web=1&e=U2NbXp). The data from Othello, WA is not in this folder, it was collected in summer, 2024.
On the other hand, The raw GPR data was preprocessed to optimize by using software Randan7 and labeled for object detection manually by Roboflow. The images processed by data argumentation for training/testing/validation are in the onedriove link: [DataProcessing](https://vandalsuidaho-my.sharepoint.com/:f:/r/personal/liujunl_uidaho_edu/Documents/uidaho/PAIRlab/LabMembers/BenqiZhang/Benqi/Project_GPRai/CVtuber/DataProcessing?csf=1&web=1&e=GC1Zzn)
In addition, here is the Roboflow official website https://app.roboflow.com/ and our ProjectID: **tuber-73gk6**.\ Link: [Tuber Dataset > Overview](https://universe.roboflow.com/benqi/tuber-73gk6)

## Raw data and B-scan images

The file explorer is accessible using the button in left corner of the navigation bar. The file suffix of raw data is .dzt. B-sacn images are generally in png format and are images processed by Randan7.

## Processed images and Datasets

Images are labelled and processed by data argumentation through Roboflow. All training results are completed and available at this onedrive link: [DataAnalysis](https://vandalsuidaho-my.sharepoint.com/:f:/r/personal/liujunl_uidaho_edu/Documents/uidaho/PAIRlab/LabMembers/BenqiZhang/Benqi/Project_GPRai/CVtuber/DataAnalysis?csf=1&web=1&e=B9tMDg). If you need to make changes based on the existing dataset or annotations, you should log in to my Roboflow account, then you can do some adjustments and generate new training/testing/validation datasets. The dataset overview is in [Tuber Dataset > Overview](https://universe.roboflow.com/benqi/tuber-73gk6)

# Yolo deployment

Official Website: [YOLOv8 -Ultralytics YOLO 文档](https://docs.ultralytics.com/zh/models/yolov8/)
Github website: [ultralytics/ultralytics: Ultralytics YOLO11 🚀](https://github.com/ultralytics/ultralytics) Yolov11 2025
[lulunowei/yolov8: YOLOv8汉化版，详细中文教程](https://github.com/lulunowei/yolov8)
Yolov11 has already became the latest vision model by Ultralytics, but the deploy methods are supposed to be same.

It is recommended to deploy locally, which makes it easier to change configuration files. Deploying in the cloud, such as Colab, is more convenient and will greatly speed up training and testing, and does not require local hardware.

- Local Deployment
	> Tutorial videos: [包会！YOLOv8训练自己的数据集_哔哩哔哩_bilibili](https://www.bilibili.com/video/BV1o44y1w77C/?spm_id_from=333.337.search-card.all.click&vd_source=dc300f9595c60dc4b949c3d8c9523407) (Just an example)
	More info are in the readme of the official repo in Github

- Cloud Deployment
	> [在谷歌colab运行YOLO系列（重要比在云服务器搭建运行快）_google colab yolo-CSDN博客](https://blog.csdn.net/qq_44870829/article/details/142714214?ops_request_misc=&request_id=&biz_id=102&utm_term=yolo%20colab&utm_medium=distribute.pc_search_result.none-task-blog-2~all~sobaiduweb~default-0-142714214.142^v102^pc_search_result_base5&spm=1018.2226.3001.4187)
	It an be directly run in the notebook by [Google Colab](https://colab.research.google.com/github/Yogender-Singh/Notebooks/blob/main/yolo-series/tutorial.ipynb)

## Models

Result models will storaged in the designated location automatically. Here are our result models: [Result_models](https://vandalsuidaho-my.sharepoint.com/:f:/r/personal/liujunl_uidaho_edu/Documents/uidaho/PAIRlab/LabMembers/BenqiZhang/Benqi/Project_GPRai/CVtuber/Result_models?csf=1&web=1&e=8Wifhc)

## Output

You can get the traing/testing/validation results and detected results followed by the corresponding command, all of my prediction results and reports are in the links above.

#  Container: Context Aggregation Network

Paper link: # Container: Context Aggregation Network [2106.01401](https://arxiv.org/pdf/2106.01401)

> Reference blog： [YOLOv8涨点技巧：手把手教程，注意力机制如何在不同数据集上实现涨点的工作，内涵多种网络改进方法_yolov8的map值过低-CSDN博客](https://blog.csdn.net/m0_63774211/article/details/133802813?spm=1001.2014.3001.5506)
> 
## Reference detailed operation

I will paste by simpfly chinese in the following content. Follow the instruction you can apply the mechanism into yolo model.

 Yolov8涨点神器：用于微小目标检测的上下文增强和特征细化网络ContextAggregation，助力小目标检测，暴力涨点
 
## Table 目录
1.[验证数据集](https://blog.csdn.net/m0_63774211/article/details/133802813?spm=1001.2014.3001.5506)

2.Context Aggregation介绍

3. Yolov8引入ContextAggregation

3.1 修改modules.py中

3.2 注册tasks.py模块

3.3 yolov8_ContextAggregation.yaml

> **Note: The following content has been purchased.

## Context Aggregation 介绍
**摘要**
卷积神经网络(CNNs)在[计算机视觉](https://edu.csdn.net/cloud/sd_summit?utm_source=glcblog&spm=1001.2101.3001.7020)中无处不在，具有无数有效和高效的变化。最近，Container——最初是在自然语言处理中引入的——已经越来越多地应用于计算机视觉。早期的用户继续使用CNN的骨干，最新的网络是端到端无CNN的Transformer解决方案。最近一个令人惊讶的发现表明，一个简单的基于MLP的解决方案，没有任何传统的卷积或Transformer组件，可以产生有效的视觉表示。虽然CNN、Transformer和MLP-Mixers可以被视为完全不同的架构，但我们提供了一个统一的视图，表明它们实际上是在神经网络堆栈中聚合空间上下文的更通用方法的特殊情况。我们提出了Container(上下文聚合网络)，一个用于多头上下文聚合的通用构建块，它可以利用Container的长期交互作用，同时仍然利用局部卷积操作的诱导偏差，导致更快的收敛速度，这经常在CNN中看到。我们的Container架构在ImageNet上使用22M参数实现了82.7%的Top-1精度，比DeiT-Small提高了2.8，并且可以在短短200个时代收敛到79.9%的Top-1精度。比起相比的基于Transformer的方法不能很好地扩展到下游任务依赖较大的输入图像的分辨率,我们高效的网络,名叫CONTAINER-LIGHT,可以使用在目标检测和分割网络如DETR实例,RetinaNet和Mask-RCNN获得令人印象深刻的检测图38.9,43.8,45.1和掩码mAP为41.3，与具有可比较的计算和参数大小的ResNet-50骨干相比，分别提供了6.6、7.3、6.9和6.6 pts的较大改进。与DINO框架下的DeiT相比，我们的方法在自监督学习方面也取得了很好的效果。

仅需22M参数量，所提CONTAINER在ImageNet数据集取得了82.7%的的top1精度，以2.8%优于DeiT-Small；此外仅需200epoch即可达到79.9%的top1精度。不用于难以扩展到下游任务的Transformer方案(因为需要更高分辨率)，该方案CONTAINER-LIGHT可以嵌入到DETR、RetinaNet以及Mask-RCNN等架构中用于目标检测、实例分割任务并分别取得了6.6，7.6，6.9指标提升。

# Yolov8引入ContextAggregation

### 3.1 修改**`modules.py`** 中
```
###################### ContextAggregation #### START by AI&CV ###############################

from mmcv.cnn import ConvModule

from mmengine.model import caffe2_xavier_init, constant_init

class ContextAggregation(nn.Module):

"""

Context Aggregation Block.

9. Args:

in_channels (int): Number of input channels.

reduction (int, optional): Channel reduction ratio. Default: 1.

conv_cfg (dict or None, optional): Config dict for the convolution

layer. Default: None.

"""

def __init__(self, in_channels, reduction=1):

super(ContextAggregation, self).__init__()

self.in_channels = in_channels

self.reduction = reduction

self.inter_channels = max(in_channels // reduction, 1)

conv_params = dict(kernel_size=1, act_cfg=None)

self.a = ConvModule(in_channels, 1, **conv_params)

self.k = ConvModule(in_channels, 1, **conv_params)

self.v = ConvModule(in_channels, self.inter_channels, **conv_params)

self.m = ConvModule(self.inter_channels, in_channels, **conv_params)

self.init_weights()

def init_weights(self):

for m in (self.a, self.k, self.v):

caffe2_xavier_init(m.conv)

constant_init(self.m.conv, 0)

def forward(self, x):

#n, c = x.size(0)

n = x.size(0)

c = self.inter_channels

#n, nH, nW, c = x.shape

# a: [N, 1, H, W]

a = self.a(x).sigmoid()

# k: [N, 1, HW, 1]

k = self.k(x).view(n, 1, -1, 1).softmax(2)

# v: [N, 1, C, HW]

v = self.v(x).view(n, 1, c, -1)

# y: [N, C, 1, 1]

y = torch.matmul(v, k).view(n, c, 1, 1)

y = self.m(y) * a

return x + y

###################### ContextAggregation #### END by AI&CV ###############################
```



## 


### 3.2 注册tasks.py模块

```
from ultralytics.nn.modules import (C1, C2, C3, C3TR, SPP, SPPF, Bottleneck, BottleneckCSP, C2f, C3Ghost, C3x, Classify,

Concat, Conv, ConvTranspose, Detect, DWConv, DWConvTranspose2d, Ensemble, Focus,

GhostBottleneck, GhostConv, Segment, ContextAggregation

)
```

> def parse_model(d, ch, verbose=True): 添加以下内容
```
if m in (Classify, Conv, ConvTranspose, GhostConv, Bottleneck, GhostBottleneck, SPP, SPPF, DWConv, Focus,

BottleneckCSP, C1, C2, C2f, C3, C3TR, C3Ghost, nn.ConvTranspose2d, DWConvTranspose2d, C3x, ContextAggregation

):
```


## 

### 3.3 yolov8_ContextAggregation.yaml

```
# Ultralytics YOLO 🚀, GPL-3.0 license

# YOLOv8 object detection model with P3-P5 outputs. For Usage examples see https://docs.ultralytics.com/tasks/detect

# Parameters

nc: 1 # number of classes

scales: # model compound scaling constants, i.e. 'model=yolov8n.yaml' will call yolov8.yaml with scale 'n'

# [depth, width, max_channels]

n: [0.33, 0.25, 1024] # YOLOv8n summary: 225 layers, 3157200 parameters, 3157184 gradients, 8.9 GFLOPs

s: [0.33, 0.50, 1024] # YOLOv8s summary: 225 layers, 11166560 parameters, 11166544 gradients, 28.8 GFLOPs

m: [0.67, 0.75, 768] # YOLOv8m summary: 295 layers, 25902640 parameters, 25902624 gradients, 79.3 GFLOPs

l: [1.00, 1.00, 512] # YOLOv8l summary: 365 layers, 43691520 parameters, 43691504 gradients, 165.7 GFLOPs

x: [1.00, 1.25, 512] # YOLOv8x summary: 365 layers, 68229648 parameters, 68229632 gradients, 258.5 GFLOPs

# YOLOv8.0n backbone

backbone:

# [from, repeats, module, args]

- [-1, 1, Conv, [64, 3, 2]] # 0-P1/2

- [-1, 1, Conv, [128, 3, 2]] # 1-P2/4

- [-1, 3, C2f, [128, True]]

- [-1, 1, Conv, [256, 3, 2]] # 3-P3/8

- [-1, 6, C2f, [256, True]]

- [-1, 1, Conv, [512, 3, 2]] # 5-P4/16

- [-1, 6, C2f, [512, True]]

- [-1, 1, Conv, [1024, 3, 2]] # 7-P5/32

- [-1, 3, C2f, [1024, True]]

- [-1, 1, SPPF, [1024, 5]] # 9

# YOLOv8.0n head

head:

- [-1, 1, nn.Upsample, [None, 2, 'nearest']]

- [[-1, 6], 1, Concat, [1]] # cat backbone P4

- [-1, 3, C2f, [512]] # 12

- [-1, 1, nn.Upsample, [None, 2, 'nearest']]

- [[-1, 4], 1, Concat, [1]] # cat backbone P3

- [-1, 3, C2f, [256]] # 15 (P3/8-small)

- [-1, 1, ContextAggregation, [256]] # 16 (P5/32-large)

- [-1, 1, Conv, [256, 3, 2]]

- [[-1, 12], 1, Concat, [1]] # cat head P4

- [-1, 3, C2f, [512]] # 19 (P4/16-medium)

- [-1, 1, ContextAggregation, [512]] # 20 (P5/32-large)

- [-1, 1, Conv, [512, 3, 2]]

- [[-1, 9], 1, Concat, [1]] # cat head P5

- [-1, 3, C2f, [1024]] # 23 (P5/32-large)

- [-1, 1, ContextAggregation, [1024]] # 24 (P5/32-large)

- [[16, 20, 24], 1, Detect, [nc]] # Detect(P3, P4, P5)
```
