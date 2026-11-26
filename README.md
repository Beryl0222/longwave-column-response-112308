# 长波辐射柱的双向分段传输与参数回传

柱辐射参数、罩层和校准种子。 仓库记录均为本地合成资料，不依赖外部数据服务。

## 数据约定

层从地表向上编号。rows 的列为柱、层、带、上行透射率、下行透射率、上行源、下行源、热容量。界面 j 在层 j 下方。端点数组按 window、opaque 顺序。底边上行量是 bottom_emission 加 reflectance 乘下行到地表的通量，地面导数与柱内回传共享同一频带。

加热率按加权净输入通量减净输出通量后除热容量。已到达的零厚层没有加热率，其界面通量仍有意义。只有提交的行出现于实际输入修订，未到记录不能提前读取。

误差容限是与相同有效资料的 float64 逐层参考结果相比较的绝对偏差。各修订号按柱资料的提交顺序解释，旧种子以已有交付时的修订为准。

## 批量辐射算子

`lwrad` 包可直接接入 Python 参数化，逐柱、逐带给出双向界面通量与逐层加热率。

```python
from lwrad import DocumentReader, OutputTerm, GradientRequest, run_document
from lwrad import request_gradients

reader = DocumentReader.from_dict(document)          # 只读，不修改输入
run = run_document(reader, revision=2, previous=1)   # 取某一交付修订
run["result"].columns["A"].heating                   # 加权加热率
run["summary"]["pending"]                            # 暂缓发布的层/方向/带
run["changes"]["A"]                                  # 更新后变为未定或数值变化的界面与层

grad = request_gradients(
    reader,
    GradientRequest(revision=2, terms=[OutputTerm("A", "heating", 1.0, layer=1)]),
)
```

语义要点：

- **分段到达**：每个频带只沿已到达的连续段扫描一次下行、一次上行，代价为 `O(层数 × 频带数)`；
  任意分段顺序、任意分法得到逐位相同的结果。
- **未定与零厚**：`None` 表示未到达，界面通量与加热率都不能发布；`heat_capacity == 0` 的已到达层
  是零厚透明层，界面通量照常发布，加热率标记为 `zero_thickness` 而不参与加权。
- **对账**：两个方向在同一物理界面各自只有一个值；`up_known` / `dn_known` 与 `heating_known`
  明确区分"已知为 0"与"尚不可知"。
- **不透光屏障**：某方向透射率恰为 0 时，该方向近侧通量可由源项单独给出并提前发布，远侧缺失层
  不再阻断它；另一方向保持未定，加热率只有在四个界面量都可算时才发布。
- **零反射率**：地面发射可提前给出，但 `dF/dρ` 仍需当时的下行到地通量。
- **零权重频带**：不改变任何加热率，其贡献恒为精确 0，但通量仍单独求解并单独记账。
- **同面对账**：`ColumnResult.reconcile(band)` 按同一物理界面成对给出上下行量及其可用性，
  `energy_budget(band)` 只在边界量齐全时给出该带净吸收，避免"柱总收支看似正常"掩盖错误的逐层倾向。
- **账目**：`pending` 条目带 `column`、`band`、`direction`、`interface`/`layer` 与缺失层号，
  可直接定位暂缓发布或暂缓回传的位置。

## 参数回传

`lwrad.gradient` 为已交付的界面通量与加热率组合给出精确伴随梯度：

- 每个频带一次反向扫描即覆盖该带全部层，标量组合共享同一对扫描；不做逐层全柱扰动，也不做全谱全层的二次展开。
- 顶端、地面发射、反照率与各层 `t_up/t_dn/s_up/s_dn`、热容量的导数各自归入正确的柱、带、层；
  同一物理层被上下行两次经过的影响合并进同一条记录。
- 请求只能引用已交付的输出；未交付的输出会在 `pending` 中给出阻断它的带/方向/层。
- 不透光屏障带来的确定通量不被解释为确定的透射率导数：`dF/dτ` 仍需要屏障后的入射值，
  缺失时该导数标为 `None` 并记录 `incident_flux_missing`。
- `GradientRequest.revision` 固定请求所依据的修订，可附 `Check` 复核当时记录的数值；
  替换过的源项不会混入旧请求。

## 校准种子

`seeds` 的每行为 `[柱, 种类, 索引, 权重]`，种类取 `heating`、`up_<带>`、`down_<带>`
或 `ground_up_<带>`。`lwrad.seeds.seed_revision` 按交付历史找出该输出首次可用的修订，
`seed_request` 据此构造带数值复核对 `GradientRequest`，因此种子不会与之后替换的源项混算。
屏障后的通量可以先发布，但相应透射率导数仍会以 `incident_flux_missing` 记入 `pending`。

## 读取与核对

在 Python 3.11 环境执行 `python -m pip install -r requirements.txt` 安装数值依赖。
`python -m unittest discover -s tests -v` 读取 `data/exchange.json`，核对资料结构，
并运行前向、分段、梯度与修订语义的测试。

按项目资料直接跑一批柱：

```python
import json
from lwrad import DocumentReader, run_document

reader = DocumentReader.from_dict(json.load(open("data/exchange.json")))
run = run_document(reader, revision=2, previous=1)
print(run["summary"]["pending"])   # 暂缓发布的层/方向/带，可直接定位
```

当前种子中 `A:up_window[2]` 在修订 1 已发布界面通量，但其上行透射率导数仍需第 0 层
（尚未到达）的入射通量，因此严格请求会给出一条 `incident_flux_missing` 记录而不返回梯度。
