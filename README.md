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

## 文件说明

- `cifar10_tutorial.ipynb`：已运行并保存执行输出的笔记本
- `cifar_net.pt`：训练后保存的模型权重
- `notes.md`：课堂实验记录
- `requirements.txt`：运行环境依赖版本
- `LICENSE`：PyTorch Tutorials 许可证

## 来源

本练习使用 PyTorch Tutorials 的 Training a Classifier 笔记本。
https://github.com/pytorch/tutorials/blob/9e8a306f78aaea3dfa867f9d7466f231f3a9c62f/beginner_source/blitz/cifar10_tutorial.py
