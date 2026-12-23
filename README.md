# Paper QA RAG ｜论文知识库问答中的多路检索与证据裁决

研究一个容易被总分掩盖的问题：论文和段落都找对了，为什么模型还会答错？

同一个段落可能同时报告准确率和召回率的最优阈值。引文逐字存在，只能证明出处。系统还要判断指标、实验条件、比较对象和答案形式是否与问题一致。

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

## 系统设计

```mermaid
flowchart TD
    Q[英文问题] --> R[原题与两种改写]
    R --> A[A · 保留完整段落]
    R --> B[B · 扩大覆盖并截取关键句]
    B --> C[C · 按缺失条件补检]
    B --> D[D · 计算各项条件覆盖率]
    Q --> E[Qwen3 向量召回与段落重排]
    A & B & C & D & E --> L[DeepSeek 阅读与引文核对]
    L --> V[分歧裁决]
    L -. 独立诊断 .-> I[隐藏原题并反向出题]
    V --> O[短答案与论文段落位置]
```

- **保留互补路线。** 两组都将原题和改写的 BM25 排名加权融合。A 读最多 10 个主段，B 在最多 28 个主段中抽取关键句。A 单独答对了 B 漏掉的 5 道题。
- **检查答案究竟在回答什么。** 反向生成问题，再比较原题与反向问题的向量。直接按相似度选择曾救回 4 题、改坏 3 题，因此在线流程将其作为复核信号。
- **固定候选后训练排序器。** 将同一题的正确和错误候选组成偏好对，按候选论文的连通分量分组，外层五折测试，内层四折选择特征与阈值。

## 实验结果与适用范围

| 实验 | 正确题数 | 评价口径 |
|---|---:|---|
| A / B / 两路分歧裁决 | 77 / 83 / 85 | 100 题 DEV，正确候选并集为 88 |
| 基线 / 多数投票 / 逻辑回归 | 87 / 89 / 91 | 固定四路候选，按论文分组的折外预测 |
| 正式集首传 / 最终提交 | 907 / 935 | 1,000 题，平台成绩，历次版本累计改进 |

DEV 曾多次用于开发。正式集最高准确率 **93.5%** 来自逐轮取证、模型回答与复核，不能从离线小例子推断。当前仓库仅发布源码、自编示例和汇总结果，不分发课程语料、测试题、答案、模型回包、提交文件或身份材料。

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
