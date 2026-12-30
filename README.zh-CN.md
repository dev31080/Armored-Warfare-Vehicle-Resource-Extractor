# 装甲战争载具资源提取器

[![中文版本](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-red)](README.zh-CN.md) | [![English Version](https://img.shields.io/badge/README-English-blue)](README.md)

**Armored Warfare Vehicle Resource Extractor** 是从《装甲战争》客户端提取载具模型、贴图、骨骼和非线性动画，生成可在 Blender 中直接打开的 `.blend` 工程的工具。导出前可在浏览器中预览**完好、装甲、残骸**三种模型，切换可用的模块和专属涂装。

## 下载和使用方法

本工具需要Blender和装甲战争客户端，使用前请先准备好

1. 点击 **Releases**，下载 **AWVRE.zip**，然后解压缩
2. 双击文件夹里的 `Armored Warfare Vehicle Resource Extractor.exe`，浏览器会自动打开操作页面，使用期间请勿关闭启动窗口。
3. 如果界面是英文的，点击右上角的中国国旗切换到中文。

> 如果页面没有自动打开，将启动窗口中 `Listening` 后的网址复制到浏览器地址栏并按回车。

### 首次使用需要进行配置

点击右上角的 **环境与导出设置**，用 **浏览** 选择前三项路径，后两项自带默认路径。

| 设置项 | 选择方法 |
| --- | --- |
| 游戏根目录 | 选择包含 `gamesdk`、`engine` 和 `localization` 的游戏安装文件夹 |
| 模型导出路径 | 选择用于保存模型和贴图的文件夹 |
| Blender 可执行文件路径 | 选中 Blender 安装目录里的 `blender.exe` 文件 |
| 预览缓存目录 | 默认使用工具目录下的 `cache` |
| 临时工作目录 | 默认使用工具目录下的 `work` |

然后点击**保存配置**，工具根目录下会生成配置文件`config.json`,并且工具会自动开始创建资源索引文件`pak_index.jsonl`和`pak_index.meta.json`

## 制作人员

**开发者**：響爷Hibiki(dev31080)