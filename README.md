# Paper QA RAG · 论文问答中的双向证据验证

**Kaggle 正式集准确率 93.5%（935 / 1,000）**，较首次提交提高 **2.8 个百分点**，净多答对 **28 题**。

在 1,585 篇 NLP 论文、81,550 个段落中回答英文短答题。系统结合 BM25、Qwen3 向量检索与重排、DeepSeek 阅读，为候选答案保留段落 ID 和原文引句。

[运行离线示例](#quickstart) · [算法设计](#method) · [对照实验](#experiments) · [正式成绩](#results) · [在线运行](#live)

> 一篇论文中，验证准确率在阈值 **0.37** 时最高，检索召回率在 **0.72** 时最高。问的是准确率，模型却答了 0.72。即使引文逐字正确，答案仍然错了。

这是[自编示例](demo.py)里的两个数值。它解释了为什么系统要再问一步，**这条证据和这个答案，实际回答了什么问题？**

<a id="method"></a>
## 算法设计

```mermaid
flowchart TD
    Q[英文问题] --> R[原题与两种改写 · BM25 排名融合]
    R --> A[A 整段阅读]
    R --> B[B 扩大覆盖并保留关键句]
    B --> C[C 按缺失条件补检]
    B --> D[D 按条件覆盖率选段]
    Q --> E[E Qwen3 论文召回与段落重排]
    B --> E
    C --> E
    A & B & C & D & E --> L[DeepSeek 生成短答案、段落 ID 和引句]
    L --> V[核对来源与逐字引文]
    V --> F[候选有分歧时回读原文裁决]
    F --> O[短答案与证据]
    V -. 可选诊断 .-> I[隐藏原题并反向出题]
    I --> S[比较原题与反向问题]
```

### 1. 用错题重叠决定保留哪些检索路线

[词法检索](retrieval.py)把原题、论文式改写和关键词查询的排名加权融合。A 最多读 10 个主段，保留上下文。B 最多取 28 个主段，从长段中截取关键句和邻句。C、D 在 B 的基础上分别补搜缺失信息、检查多项条件能否同时满足。

[语义路线](pipeline.py)先用 Qwen3-Embedding-8B 检索论文摘要，前 7 篇各取最多 3 段。合入词法检索和补检结果，去重后最多 52 段，再用 Qwen3-Reranker-8B 取前 12 段，与其他路线的高排名段落一起分配阅读预算。

### 2. 双向证据验证

- **正向**　从题目找原文，让 DeepSeek 给出 `answer`、`pid` 和 `quote`。检查段落是否在本轮输入中、引句是否逐字存在。候选有分歧时，回到原文比较实验对象、指标、单位和限定条件。
- **反向**　隐藏原题，只给模型段落和候选答案，请它生成一道能由该答案回答的问题。用 Qwen3 向量的余弦相似度比较两个问题。以上面的 0.72 为例，反向问题可能问的是“什么阈值使召回率最高”，从而暴露指标错配。

在 DEV 上，直接取反向相似度最高的候选救回 4 题，也改坏了 3 题（87 → 88）。因此在线模式下 `--reverse` 只记录反向问题和相似度，供复查使用，不覆盖裁决结果。

### 3. 把答案选择变成可学习的排序问题

固定 A–D 四路输出，在同一题内合并相同答案。用支持路线、票数、答案形式、通过核验的引文数以及题目与引文的词项重合度构造特征。对每组正确和错误候选，计算两个方向的特征差，训练逻辑回归学习候选偏好。

同一论文可能被多道题引用。[嵌套交叉验证](rank/nested-select.py)将共享候选论文的题目按连通分量分组，内层 4 折选特征与阈值，外层 5 折生成折外预测。论文 ID 仅用于分组。

<a id="experiments"></a>
## DEV 对照实验

**检索和选择分别损失了多少题？** 在 100 道开发题中，A、B 同时答对 72 题，只有 A 答对 5 题，只有 B 答对 11 题，两路都错 12 题。

| 实验 | 正确题数 / 100 | 观察 |
|---|---:|---|
| A 整段阅读 | 77 | 多保留了 5 个 B 没答对的答案 |
| B 扩大覆盖 | 83 | 覆盖范围和回答要求同时改变 |
| A + B 原文裁决 | **85** | 相比 B 救回 3 题，改坏 1 题 |
| A、B 正确候选并集 | 88 | 还有 3 题可通过选对候选解决，另 12 题需要新候选 |

**固定候选，只改选择策略。** 以下实验使用同一批四路候选，排除了重新生成答案造成的波动。

| 选择策略 | 正确题数 / 100 | 相对基线救回 / 改坏 |
|---|---:|---:|
| 基线 | 87 | — |
| 多数投票 | 89 | 2 / 0 |
| 成对逻辑回归排序 | **91** | **4 / 0** |
| 已知标准答案时的候选上限 | 96 | 仅供诊断 |

DEV 在开发过程中反复使用。两组实验的候选池不同，分数不能相加。候选上限表示至少一路答对的题数，实际推理时无法预知。

<a id="results"></a>
## 正式集成绩

| Kaggle 准确率 | 较上一行净增 | 主要改动 |
|---|---:|---|
| 90.7% | — | 冻结首批 1,000 条预测 |
| 92.2% | +15 题 | 独立重答、扩大证据范围，对分歧回读原文 |
| 92.5% | +3 题 | 补答，结合相邻段落取正文中的精确值 |
| 92.9% | +4 题 | 跨论文反查原句，复核引文和题目限制 |
| 93.2% | +3 题 | 联合多项指标定位证据，扩展关系词，区分筛选条件和控制变量 |
| **93.5%** | **+3 题** | 核对引用归属、比较范围，取同时满足两项条件的名单交集 |

表中合并了部分相邻版本。平台只返回总分，净增题数来自分差。最终成绩来自多轮提交、模型复核和针对具体问题的规则修订，包含人工判断。公开代码可以运行新问题，历史提交的完整复现还需要未公开的课程数据和逐轮记录。

<a id="quickstart"></a>
## 一分钟离线示例

使用 Python 3.11，无需安装依赖、下载数据或配置 API。

```bash
git clone https://github.com/cjhzr6/paper-qa-rag.git
cd paper-qa-rag
python demo.py
```

示例用三段自编材料测试 BM25 与数值抽取。Cedar 的验证准确率在 0.37 达到最高，检索召回率在 0.72 达到最高。程序应输出 `0.37`、段号 `p1`，并验证引文。

换成自己的 UTF-8 CSV 时，每行是一段原文，表头为 `id,paper,section,loc,text`，段号唯一，同篇段落按原顺序排列。

```bash
python qa.py --corpus my_papers.csv --question "What threshold gave the highest validation accuracy?"
```

结果写入 `output/offline_query.jsonl`。离线子句抽取只用于测试检索与出处。复杂问答需要模型阅读。

<a id="live"></a>
## 使用模型

安装 `python -m pip install -r requirements.txt`。将有权使用的语料放到 `data/sufe-nlp-26-autumn-project/corpus.csv`。在进程环境中配置 `DEEPSEEK_API_KEY`，如需向量和重排还需 `QWEN_BASE` 与 `QWEN_API_KEY`。服务需支持 embeddings 和 rerank。模型名可用 `DEEPSEEK_MODEL` 调整。

```bash
python pipeline.py --live --no-qwen --question "Which metric was used for evaluation?"
python pipeline.py --live --reverse --question "Which metric was used for evaluation?"
```

在线模式会向配置的服务发送题目和论文文本并产生费用。语义路线会编码整个论文库。请勿将密钥写进代码或提交到 Git。

## 代码导航

| 模块 | 功能 |
|---|---|
| [retrieval.py](retrieval.py) · [pipeline.py](pipeline.py) | BM25、排名融合、二轮补检、语义重排与引文复核 |
| [selector.py](selector.py) · [rank](rank) | 候选特征、成对学习、嵌套验证和可选部署 |
| [inspect_case.py](inspect_case.py) · [main.py](main.py) | 历史案例、评分、训练及文件校验 |
| [formal.py](formal.py) · [refine.py](refine.py) | 阶段性复查与引用归属、比较范围、名单交集的规则 |
| [rag93](rag93) | 初版答案选择和本地评分模块 |

**历史复现需要原始课程工作区。** 只有持有原始项目数据与预测记录时才使用 `run_all.py`、无参数的 `pipeline.py` 或 `--learned`。需从自己的提交包“代码”目录补入 data、frozen、history 及 rank 下的两个 nested-select 参照结果。原始记录不在这个仓库内。

## 相关论文

[Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401) · [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) · [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114) · [Chain-of-Verification](https://arxiv.org/abs/2309.11495) · [Pairwise preference learning](https://doi.org/10.1145/775047.775067)
