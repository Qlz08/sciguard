# 结构化选模与光杠杆实验

通用数据在 `sciguard run` 的原有参数上加 `--structured-planning` 即可启用。API 入口为 `TaskRequest.metadata["structured_planning"] = True`。内置快路径维持原样。已注册的光杠杆多表任务自动使用模板。

## 从目录准备任务

单表实验可用 `--template` 明确指定模板。将下列示例的目录路径与题号替换为本地已验证条目。加上 `--prepare-only` 只运行输入检查和模板规划，不调用在线模型。正式执行仍使用现有任务编排、报告与审计流程。

```powershell
sciguard run --catalog catalog.json --dataset-id lens --template thin_lens --prepare-only
sciguard run --catalog catalog.json --dataset-id pendulum --template damped_pendulum_g --static-param L=1000:mm:1 --prepare-only
sciguard run --catalog catalog.json --dataset-id liquid --template liquid_expansion --static-param beta_glass=0.000025:1/K:0.000001 --prepare-only
```

多表光杠杆使用已有的多表入口。单表模板不自动猜测跨文件配对。

## 独立检查

`sciguard review <交付目录> --deterministic-only --check-replay` 在本地 Docker 中核对交付结果。多表任务只带入计划列出的输入表，逐个校验 SHA-256。请保留 `inputs_staged` 下的原表。

额外的物理解读审稿需显式选择 `--scientific-review`，并在当前进程环境中单独设置 `REVIEW_LLM_BASE_URL`、`REVIEW_LLM_API_KEY`、`REVIEW_LLM_MODEL`。仅在允许向该 HTTPS 服务发送研究内容时使用。它接收经过凭据特征过滤的报告节选（至多 8000 个字符）、实验类型、模板假设、行数和至多 40 个通道的摘要。报告节选可能含测量值和实验背景。程序不会自动使用主模型凭据。

补充意见须引用节选原文，只能增加问题。原文引用通过校验并不保证物理判断正确。审稿不可用时，CLI 返回非零退出码并注明只完成了确定性检查。审稿模型的可用性和效果需要独立在线验证。

## 怎样读结果

- `analysis_plan.json` 的 `candidate_ledgers` 按通道列出 11 个模型。一行一个状态。原尺度误差可比较的模型包括线性、二次、三次、指数、幂律和符合定义域的 Arrhenius。输入必须为同一批观测。时间序列与重复测量暂不参与逐行留一排名。
- 结构特征和模板约束先于误差排序。通用误差策略 1.0 将不超过最小误差的 1.05 倍加 64 个浮点末位单位的模型视为并列。这是可复核的工程容差，不能解读为显著性检验。
- `selection_decisions` 保存决定和候选。并列时才允许规划模型从用户提供的实验名称或背景引用原文。程序校验出处、原文和候选范围，引用是否足以支持物理结论仍须审阅。
- 无法选择的任务进入 `BLOCKED`，查看 `selection_pending.json`。缺失的仪器限差不会由模型补填。
- 计划的 `selection_sha256` 绑定账本和决定，计算结果也带有该摘要。审计会对照计划哈希和实际执行模型。普通 SHA-256 只能检测不一致，并非数字签名。

## 光杠杆输入

在多表实验入口选择 `youngs_modulus_optical_lever`，提交包含以下两张 CSV 的目录。表名可变。示例中 `delta_inst` 是仪器误差半宽，按均匀分布处理。

```csv
parameter,value,unit,delta_inst,delta_unit
L,1000,mm,0.001,mm
D,1500,mm,0.001,mm
b,60,mm,0.001,mm
d,0.5,mm,0.001,mm
d,0.5,mm,0.001,mm
d,0.5,mm,0.001,mm
```

```csv
mass_kg,n_load_mm,n_unload_mm,delta_inst,delta_unit
0,10,10,0.01,mm
0.5,16,16,0.01,mm
1,22,22,0.01,mm
1.5,28,28,0.01,mm
2,34,34,0.01,mm
2.5,40,40,0.01,mm
```

L 是金属丝原长，D 是镜尺距离，b 是光杠杆臂长，d 是金属丝直径。大小写有别。可附加带单位的 g，缺省使用课程约定的 9.80 m/s² 并在报告中披露。要求质量互异、两支读数齐全，标尺方向使斜率为正。

在小角度、弹性范围和质量误差可忽略的假设下，主结果使用两支读数均值对质量的最小二乘斜率。偶数个等间隔载荷还会比较逐差斜率。报告列出最大加减载差，未规定滞后合格阈值。预算按各输入量独立传播，单个载荷下两支读数共用仪器，仪器分量不除以 √2。仪器相关性不符合这些条件时应重新评估预算。

该合成例预期得到约 207.96 GPa。运行 `pytest -q tests/eval_v2` 可离线验证，需本地 Docker 镜像。测试不访问线上模型，也不授权技能晋级。

## 薄透镜输入

`TaskRequest` 选择 `thin_lens` 和 `data_only_no_ledger`。每一行是独立的共轭位置测量，实物、会聚薄透镜和实像屏沿正向排列。六列均为毫米，后三列是三个位置均值各自的 A 类标准误，必须为正。每组内的三次位置读数按独立处理。若同一位置读数跨行复用或存在公共标尺比例误差，本版本的独立组假设不成立。

```csv
x_object_mm,x_lens_mm,x_screen_mm,ua_object_mm,ua_lens_mm,ua_screen_mm
475,600,1100,1,2,1
455,605,905,1,2,1
410,610,810,1,2,1
315,615,765,1,2,1
120,620,745,1,2,1
```

预期焦距为 0.100 m。拟合保留物距与像距的负协方差，输出局部线性传播的 A 类不确定度。缺少仪器分量时合成不确定度为 N/A。

## 阻尼单摆输入

`damped_pendulum_g` 接受一条时间与角度序列，例如列名 `time_s,angle (rad)`，并要求显式确认摆长 L。可用 `--static-param L=1000:mm:1` 传入 1000 mm 摆长及 1 mm 标准不确定度。缺少摆长时停止选模，缺少其标准不确定度时保留 g 的 A 类分量。

模型假设小角度、线性黏滞阻尼和摆长与拟合独立。拟合振幅按 exp(−γt) 衰减，ω 为阻尼角频率，使用 g = L(ω² + γ²) 和完整的 ω、γ 协方差子矩阵。请先确认这些假设适用。旧版通用振荡任务不自动采用这项物理修正。

## 液体体膨胀输入

`liquid_expansion` 使用开尔文温度和表观相对体积变化 ΔV/V₀。每个温区一个 `fraction_<标识> (1)` 列，标识由英文字母和数字组成。用户分段，每段至少三个温度，段外留空。输入为比值，百分数须先除以 100。不要重复输入同一温度的多行记录。

```csv
temperature_K,fraction_low (1),fraction_high (1)
280,0,
285,0.0035,
290,0.007,
300,,0
305,,0.004
310,,0.008
```

提供容器**体**膨胀系数，例如 `--static-param beta_glass=0.000025:1/K:0.000001`。在热平衡且相对变化很小的条件下，每段结果为表观斜率加容器系数。示例预期为 0.000725 和 0.000825 K⁻¹。仪器分量按给定的容器系数标准不确定度处理，温度轴和体积比无额外系统误差是此预算的前提。两段共享同一修正，`shared_variance` 记录这部分协方差。
