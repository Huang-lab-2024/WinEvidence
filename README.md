# WinEvidence

本仓库包含 WinEvidence 的代码、配套数据和 Windows 可执行程序。

## 目录说明

- `code/`：项目代码与依赖列表。
- `data/annotation/`：标注和评估数据。
- `data/lexicons/`：实体与别名词典。
- `data/raw/`：原始输入数据。
- `software/`：Windows 可执行程序及其说明。
- `prepare_data.py`：大数据还原与完整性校验脚本。

## 首次克隆后还原数据

为控制仓库体积并适应 GitHub 免费 Git LFS 额度，以下两个大文件在仓库中以 gzip 压缩格式保存：

- `data/raw/pubtator.xml.gz`：约 20.9 MiB，还原为 `data/raw/pubtator.xml`。
- `data/lexicons/variant_alias.json.gz`：约 104.8 MiB，由 Git LFS 管理，还原为 `data/lexicons/variant_alias.json`。

需要安装 Git、Git LFS 和 Python 3，然后执行：

```bash
git clone https://github.com/Huang-lab-2024/WinEvidence.git
cd WinEvidence
git lfs pull
python prepare_data.py
```

脚本会流式解压，不会把整个文件一次性读入内存，并通过 SHA-256 校验还原结果。原始数据合计约 1.46 GiB，请预留足够磁盘空间。

如果原始文件已经存在且校验通过，脚本会跳过；如果文件内容不一致，默认不会覆盖。确认需要重新生成时执行：

```bash
python prepare_data.py --overwrite
```

还原后的两个大文件已加入 `.gitignore`，不会被重复提交；仓库中长期保留压缩版本。

## 后续更新

```bash
git add <改动的文件或目录>
git commit -m "本次改动说明"
git push
```
