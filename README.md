# CIFAR-10 分类器练习

- 学校：广州大学
- 班级：电气241（科创）
- 姓名：张振善
- 学号：32407700024

## 实验内容

本练习基于 PyTorch Tutorials 的 *Training a Classifier* 笔记本，在 CIFAR-10 数据集上训练一个小型卷积神经网络（CNN），并在测试集上检验分类效果。

- 输入：32×32 彩色图像，RGB 三通道
- 网络：两层卷积 + 三层全连接的小型 CNN
- 训练：SGD，学习率 0.001，动量 0.9，批次大小 4，训练 2 轮
- 测试集准确率：55.35%（5535 / 10000）

## 进阶训练结果

笔记本末尾额外做了一组改进训练，把准确率从 55.35% 提升到 **92.04%（9204 / 10000）**。

| 改动 | 教程原配置 | 改进配置 |
| --- | --- | --- |
| 网络 | 2 层卷积 + 3 层全连接 | 6 层卷积（每层带 BatchNorm）+ 3 次最大池化 + 2 层全连接，2.20M 参数 |
| 数据增强 | 无 | 随机裁剪（padding=4）+ 随机水平翻转 |
| 优化 | SGD 0.001 固定 | SGD 0.1 + OneCycle 调度，动量 0.9，权重衰减 5e-4 |
| 训练规模 | 2 轮 / 批次 4 | 20 轮 / 批次 128 |
| 归一化 | mean=0.5, std=0.5 | 使用 CIFAR-10 真实均值方差 |

纯 CPU（14 线程）训练 20 轮，用时 52.6 分钟，逐轮结果见 notebook 末尾单元的输出。

## 文件说明

- `cifar10_tutorial.ipynb`：已运行并保存执行输出的笔记本
- `cifar_net.pt`：训练后保存的模型权重
- `notes.md`：课堂实验记录
- `requirements.txt`：运行环境依赖版本
- `LICENSE`：PyTorch Tutorials 许可证

## 来源

本练习使用 PyTorch Tutorials 的 Training a Classifier 笔记本。
https://github.com/pytorch/tutorials/blob/9e8a306f78aaea3dfa867f9d7466f231f3a9c62f/beginner_source/blitz/cifar10_tutorial.py
