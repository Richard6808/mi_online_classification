## 研究一个问题：

因果滤波相较于零相位滤波，会不会影响 EEGNet 的运动想象分类性能？

因为因果滤波不仅会改变相位，还会改变信号的瞬态响应。最终模型可能需要适应这种变化。

在保持相同数据划分、相同 EEGNet 结构和相同训练参数的条件下，比较：
- 零相位滤波 + EEGNet
- 因果滤波 + EEGNet

## 有一个更深层的问题：真实 BCI 不一定有实验提示
BCI Competition IV 2a 是有明确实验流程和提示的。

但是，如果将来我们希望实现更自然的脑机接口，例如受试者可以随时想象左手运动、右手运动，而不需要屏幕提示，那么系统就不能依赖预先知道的 Trial 边界。

这时需要考虑：
- 连续运动想象解码（Continuous MI Decoding）
- 运动想象状态检测（MI Detection）
- 意图起止检测（Intent Onset/Offset Detection）
- 空闲状态与运动想象状态分类（Rest vs MI）

## 分阶段实现的研究路线：先完成事件驱动型在线运动想象识别，再扩展为不依赖实验提示的自由连续识别。


有没有已经做过的连续自由识别的科研项目？
Motor Imagery Classification for Asynchronous EEG-Based Brain-Computer Interfaces
Continuous detection of motor imagery in a four-class asynchronous BCI
BCI Competition IV – Data Set I: Learning Discriminative Patterns for Self-Paced EEG-Based Motor Imagery Detection（2012）
A continuous pursuit dataset for online deep learning-based EEG brain-computer interface（Scientific Data，2024）
在一个trial里想象的次数会有影响吗

## 1023伪迹处理
A01T数据集有15个专家标注的伪迹，但实时脑电分类不能提供伪迹判断，所以训练时要包含伪迹，后续分析伪迹对模型分类性能的影响。


## 任务驱动型在线运动想象识别系统
![alt text](image-1.png)