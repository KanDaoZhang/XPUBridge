# 昇腾 NPU 迁移诊断报告

扫描目标 `llm_training`。成功扫描 4 个文件，4 个文件命中规则，共 15 处。

**迁移复杂度总分：48**。同一文件同类 L3 阻塞计分一次，cpp_extension 导入仅作提示。

成功扫描 54 个物理行（含注释和空行）。**Score / KLOC：888.889**。**L3 阻塞文件数：4**。

| 风险层级 | 含义 | 命中数 | 基准权重 | 计入分数 |
| --- | --- | ---: | ---: | ---: |
| L1 | API 映射 | 7 | 1 | 7 |
| L2 | 性能或精度复核 | 3 | 3 | 9 |
| L3 | 第三方库或自定义算子适配 | 5 | 8 | 32 |

加载 `import torch_npu` 后使用 `torch.npu` 和统一 AMP 接口。

## 详细问题

### `kernels/scale.cu`

**L3 · `custom.cuda_source`**　行 1，列 1，计 8 分

```cpp
#include "scale.cuh"
```

清点 CUDA 内核、运行时调用及启动配置，评估现有 NPU 算子或 Ascend C 实现。

### `kernels/scale.cuh`

**L3 · `custom.cuda_header`**　行 1，列 1，计 8 分

```cpp
#pragma once
```

核对头文件里的设备函数、宏与模板，追踪引用它的编译单元并验证移植结果。

### `setup.py`

**L3 · `custom.cpp_extension`**　行 2，列 6，计 0 分

```python
from torch.utils.cpp_extension import BuildExtension, CUDAExtension as DeviceExtension
```

核对扩展的源文件和编译参数。区分纯 CPU 扩展、CUDA 内核和可直接复用的绑定。

**L3 · `custom.cuda_extension`**　行 6，列 18，计 8 分

```python
DeviceExtension("training_kernels", ["kernels/scale.cu"])
```

此构建目标使用 CUDA 工具链。拆分主机绑定与设备代码，配置昇腾工具链并验证扩展加载。

### `train.py`

**L1 · `import.cuda`**　行 2，列 8，计 1 分

```python
import torch.cuda as tc
```

建议替换为 `torch.npu`。

将已覆盖的 CUDA 导入迁移到 NPU 后端，并保留局部别名。

**L3 · `custom.flash_attn`**　行 4，列 6，计 8 分

```python
from flash_attn import flash_attn_func
```

核对注意力的布局、掩码、变长和反向接口，选择兼容的昇腾融合注意力实现并做输出及梯度对比。

**L1 · `import.cuda_amp`**　行 5，列 6，计 1 分

```python
from torch.cuda.amp import GradScaler, autocast
```

建议替换为 `torch.amp`。

将已覆盖的混合精度导入迁移到 torch.amp，调用处显式选择 npu。

**L1 · `cuda.set_device`**　行 10，列 5，计 1 分

```python
tc.set_device(rank)
```

建议替换为 `torch.npu.set_device`。

按本地进程编号设置 NPU。若参数含 CUDA 设备字符串，也需迁移设备名。

**L1 · `dist.init_nccl`**　行 11，列 37，计 1 分

```python
dist.init_process_group(backend="nccl")
```

建议替换为 `'hccl'`。

将进程组后端改为 hccl，并在各进程中加载 torch_npu。

**L1 · `cuda.current_device`**　行 12，列 14，计 1 分

```python
tc.current_device()
```

建议替换为 `torch.npu.current_device`。

读取当前 NPU 的逻辑编号。

**L1 · `amp.cuda_scaler`**　行 15，列 14，计 1 分

```python
GradScaler()
```

建议替换为 `torch.amp.GradScaler("npu", …)`。

使用 NPU 梯度缩放器，迁移后对比溢出次数和损失曲线。

**L2 · `perf.loader_pin_memory`**　行 16，列 59，计 3 分

```python
DataLoader(dataset, batch_size=2, pin_memory=True)
```

在目标版本上对比页锁定开关与异步拷贝组合的吞吐、主机内存占用和数据等待时间。

**L1 · `amp.cuda_autocast`**　行 21，列 14，计 1 分

```python
autocast(dtype=torch.float16)
```

建议替换为 `torch.amp.autocast("npu", …)`。

切换混合精度上下文，按目标卡确认 FP16 或 BF16 的适用性。

**L2 · `perf.nonzero`**　行 30，列 18，计 3 分

```python
torch.nonzero(labels != -100)
```

输出长度取决于输入数据。若只需掩码归约，可保留布尔掩码，比较目标 NPU 上的同步次数和耗时。

**L2 · `perf.loop_item`**　行 31，列 23，计 3 分

```python
loss.detach().item()
```

若接收者是设备张量，每次读取 Python 标量都可能等待设备。优先在设备上累计，再按日志周期取值。
