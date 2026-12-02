# Penn Action 数据核验记录

2026-11-09 从[官方页面](https://dreamdragon.github.io/PennAction/)指向的[宾夕法尼亚大学压缩包](https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz)下载，原包保存在 `dataset/Penn_Action/Penn_Action.tar.gz`。

- 文件大小：3,235,203,923 字节。
- SHA-256：`e3e41bd99deb7b3beb9785f78b209de272bb0fa60ff4432ffa88118907a797de`。
- 解压条目：168,500 个，路径和类型安全检查通过。
- 标签：2,326 个视频、163,841 帧、15 类动作。官方训练 1,258 个视频（`train=1`），测试 1,068 个视频（`train=-1`）。官方划分未改动。
- 共有 12 点映射：2,326 个 `.npz`，存于 `dataset/Penn_Action/common12/`。原始 13 点 `.mat` 留存。
- 帧号连续性、图片数与标签帧数、x/y/visibility 的 `[T,13]` 形状及可见性 0/1 检查通过。
- 异常共 167 条，详见 `dataset/Penn_Action/audit.json`：165 个视频的 `dimensions` 图像宽度元数据与第一帧 JPEG 实际宽度不同；视频 `1154`、`1865` 的 `bbox` 各比标签少一帧。未来读取图像时应以实际 JPEG 尺寸为准；需要边界框的训练流程应单独处理这两个视频。

官方页面要求使用数据集时引用 Zhang、Zhu 与 Derpanis 的 ICCV 2013 论文，但没有明确列出许可证或再分发条款。本课程项目保留来源和论文引用，不重新分发原始数据；若需公开发布，应向维护者确认条款。没有查到官方发布的校验和，因此这里的 SHA-256 用于本地复核，并不等于上游签名验证。

复核命令：

```powershell
conda activate pytorch
python scripts/audit_penn_action.py
python -m unittest tests.test_motion_prediction -v
```
