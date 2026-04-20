
* 主线模型：**DeBERTa-v3**
* 传统基线：**LR / Balanced LR / LinearSVM**
* 负面评论支持：**LLM / 启发式归因**
* 页面支持：**单条评论分析 + 概率展示 + 建议生成 + JSON 导出**

---

# 一、项目 2 最终 README 完整版

````md
# 顾客评论情感分析与问题归因系统

一个面向门店 / 餐饮 / 零售场景的评论理解原型系统。项目以顾客评论为输入，先使用 DeBERTa-v3 微调模型完成情感三分类（negative / neutral / positive），再对负面评论进行问题归因，并输出基础处理建议。系统提供前端演示页面，可完成单条评论分析、概率展示、归因结果展示与 JSON 导出。

本项目的目标不是构建生产级评论平台，而是在公开评论数据上搭建一个**现代预训练模型主线 + 传统 baseline 对照 + 归因与建议闭环**的完整原型。

---

## 1. 项目背景

顾客评论不仅反映满意度，还能暴露服务、价格、等待时间、商品质量、环境体验等具体问题。在真实业务环境中，仅做“正负面分类”是不够的，还需要进一步回答：

- 这条评论整体是正向、中性还是负向？
- 如果是负向，问题更偏向服务、价格、等待时间还是商品质量？
- 门店或运营侧可以采取什么处理建议？

相比传统 TF-IDF + Logistic Regression 路线，本项目尝试使用现代预训练模型作为主线，构建一个更接近当前 NLP / 大模型应用岗位要求的评论分析原型。

---

## 2. 项目目标

本项目主要完成以下闭环：

1. 评论数据清洗与标签映射  
2. 情感三分类模型训练（negative / neutral / positive）  
3. 传统模型 baseline 对照  
4. 现代预训练模型主线构建  
5. 负面评论问题归因  
6. 处理建议生成  
7. Streamlit 页面演示  
8. 分析结果导出  

---

## 3. 技术路线

系统整体流程如下：

**评论文本 → 文本清洗 → DeBERTa-v3 情感分类 → 若为负向则进入问题归因 → 输出建议 → 页面展示与 JSON 导出**

### 3.1 主线模型
- **DeBERTa-v3 微调三分类**
- 当前作为项目 2 的主叙事模型

### 3.2 传统 baseline
- TF-IDF + Logistic Regression
- Balanced Logistic Regression
- LinearSVM

这些传统方法保留为对照基线，而不再作为项目主线。

### 3.3 归因模块
对于被识别为 negative 的评论，系统进一步做单标签问题归因，类别包括：

- `service`
- `product_quality`
- `price`
- `environment`
- `waiting_time`
- `other_negative`

当前实现为：
- 优先使用 **LLM 归因**
- 若 LLM 不可用，则自动回退到 **启发式关键词归因**

### 3.4 建议生成
基于归因类别输出模板化建议，例如：
- 服务类问题 → 复查门店服务 SOP
- 等待时间类问题 → 复查高峰时段排班与流程
- 价格类问题 → 复查价格标签与促销话术

---

## 4. 数据说明

### 4.1 数据来源
项目当前基于公开英文评论数据集构建实验样本，主要用于验证评论分类与归因链路，而非宣称覆盖真实企业评论分布。

### 4.2 标签定义
情感标签统一映射为三类：

- `negative`
- `neutral`
- `positive`

### 4.3 数据划分
项目使用训练集、验证集和测试集进行实验；其中：
- 传统 baseline 使用较大规模划分做对照
- DeBERTa 主线当前已完成云端子集训练验证，并产出测试报告与前端可用模型

### 4.4 数据边界
当前数据仍然是公开英文评论，不等同于真实门店业务评论，因此结论适用于原型阶段，不应直接外推为生产结论。

---

## 5. 项目结构

```bash
customer-review-analysis/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
│       ├── train.csv
│       ├── valid.csv
│       └── test.csv
├── outputs/
│   ├── models/
│   │   ├── deberta_sentiment/
│   │   ├── baseline_lr.joblib
│   │   ├── baseline_lr_balanced.joblib
│   │   └── baseline_linear_svm.joblib
│   ├── predictions/
│   │   ├── test_predictions.csv
│   │   ├── test_predictions_svm.csv
│   │   └── test_predictions_deberta.csv
│   └── reports/
│       ├── baseline_lr_summary.json
│       ├── baseline_linear_svm_summary.json
│       ├── deberta_summary.json
│       ├── deberta_valid_report.txt
│       └── deberta_test_report.txt
├── scripts/
│   ├── 02_download_or_load_data.py
│   ├── 04_train_baseline.py
│   ├── 04b_train_linear_svm.py
│   ├── 04c_train_lr_balanced.py
│   └── train_deberta.py
└── src/
    ├── data/
    ├── models/
    │   └── deberta_classifier.py
    └── attribution/
        └── llm_attributor.py
````

---

## 6. 主线模型：DeBERTa-v3

### 6.1 模型定位

DeBERTa-v3 是项目 2 的现代主线模型，用于替代“传统机器学习做主模型”的旧叙事。当前版本采用三分类头进行微调，输出：

* 情感类别
* 三类概率
* 置信度

### 6.2 当前训练设置

当前已完成一版可用训练结果，配置特征包括：

* 模型：`microsoft/deberta-v3-base`
* 训练轮数：1 epoch
* max_length：128
* 类别权重：启用
* 训练环境：云端 GPU
* 当前结果主要用于验证主线可行性与支撑页面演示

### 6.3 当前结果（已验证版本）

在当前子集测试配置下，模型取得如下表现：

* **Test Accuracy = 0.808**
* **Test Macro-F1 = 0.7616**
* **Test Weighted-F1 = 0.8113**

分类别表现：

* negative: F1 = 0.87
* neutral: F1 = 0.55
* positive: F1 = 0.87

说明：

* 模型整体表现稳定
* neutral 类仍然是最难类别，但已达到可展示水平
* 该结果足以支撑项目主线从传统 LR 迁移到现代预训练模型

---

## 7. 传统 baseline 对照

为避免“只展示现代模型、缺乏对照”的问题，项目保留了传统模型基线：

### 7.1 TF-IDF + Logistic Regression

* 作为基础对照模型
* 优点：训练快、推理快、实现稳定
* 缺点：对语义表达和复杂上下文不够敏感

### 7.2 Balanced LR

* 在类别不均衡场景下对 neutral 类有一定改善
* 作为旧主线的强化版对照

### 7.3 LinearSVM

* 用作另一条经典线性分类基线
* 与 LR 共同说明传统方法的上限

### 7.4 当前定位

在本项目中，这些方法的作用是：

* 提供实验对照
* 说明现代主线的必要性
* 作为“传统方法 vs 现代预训练模型”的比较基础

而非继续作为项目最终主模型。

---

## 8. 归因模块

### 8.1 归因目标

当评论被识别为 `negative` 后，系统继续判断该评论更偏向哪类问题：

* 服务体验
* 商品质量
* 价格感知
* 环境体验
* 等待时间
* 其他负面问题

### 8.2 当前实现

当前实现采用两级策略：

#### 一级：LLM 归因

若已配置可用 API，则使用大模型根据 Few-shot 提示词输出 JSON：

```json
{
  "category": "service",
  "reason": "staff was rude"
}
```

#### 二级：启发式回退

若 API 不可用、返回异常或解析失败，则自动回退到关键词规则匹配，不影响主页面运行。

### 8.3 当前定位

该模块的价值不在于追求“归因绝对精确”，而在于让系统从“情感分类 demo”升级为“带问题解释能力的应用原型”。

---

## 9. 建议生成

归因完成后，系统会给出一条简短处理建议。例如：

* 服务问题 → 复查服务 SOP，并在高峰期增加引导或收银支持
* 商品质量问题 → 复查质检与出品流程
* 价格问题 → 复查价格标签、促销规则与话术一致性
* 等待时间问题 → 复查排班与取餐流程

当前建议为模板化输出，后续可升级为 LLM 动态建议生成。

---

## 10. 前端演示

项目使用 Streamlit 提供交互式页面，支持：

* 单条评论输入
* 示例评论选择
* 情感分类结果展示
* 概率分布展示
* 清洗后文本展示
* 负面评论归因结果展示
* 处理建议展示
* 分析结果 JSON 导出
* 测试集预测样例预览

### 当前页面逻辑

* positive / neutral：展示分类结果与概率
* negative：额外展示归因类别与建议

---

## 11. 启动方式

### 11.1 安装依赖

```bash
pip install -r requirements.txt
pip install transformers datasets evaluate accelerate sentencepiece protobuf openai
```

### 11.2 数据准备

```bash
python scripts/02_download_or_load_data.py --source hf --train_limit 20000 --test_limit 2000
```

### 11.3 传统 baseline 训练

```bash
python scripts/04_train_baseline.py
python scripts/04b_train_linear_svm.py
python scripts/04c_train_lr_balanced.py
```

### 11.4 DeBERTa 主线训练

示例命令：

```bash
python scripts/train_deberta.py --model_name microsoft/deberta-v3-base --epochs 1 --train_limit 4000 --valid_limit 1000 --test_limit 1000 --train_bs 4 --eval_bs 8 --grad_accum 1 --max_length 128
```

### 11.5 启动前端

```bash
streamlit run app.py
```

---

## 12. 示例评论

### 正向

* Amazing place, friendly staff, and the drinks were delicious.
* Great food and very welcoming service.

### 中性

* The food was okay, nothing special, but not bad either.
* It was fine overall, just average.

### 负向

* The staff was rude and the service was painfully slow.
* Too expensive for such a small portion, and I waited forever.
* The place was dirty and the cashier ignored us.

---

## 13. 当前结论

当前版本已经完成一个完整的评论分析原型闭环：

* 现代主线模型：DeBERTa-v3
* 传统 baseline 对照：LR / Balanced LR / SVM
* 负面评论问题归因
* 处理建议输出
* 前端页面演示
* 分析结果导出

因此，本项目可以被视为一个**现代预训练模型驱动的评论分析与问题解释原型**，而不再是传统 TF-IDF 分类作业。

---

## 14. 当前局限

* 当前主线结果基于子集训练配置，仍不是完整 full-train 最终版
* 数据仍为公开英文评论，不是企业真实门店评论
* 归因模块当前仍以单标签归因为主，不能覆盖多问题并存情况
* 处理建议当前为模板化规则，不是完全动态生成
* neutral 类仍然是最难类别，后续仍可继续优化

---

## 15. 后续优化方向

1. 扩大 DeBERTa 训练规模并补更多 epoch
2. 补充 Qwen LoRA 分支，形成“大模型微调”实验支线
3. 将归因模块进一步统一到同一 backbone
4. 支持多标签问题归因
5. 引入真实门店评论或近业务分布数据
6. 将建议模块升级为 LLM 动态生成

````

