# 许可与素材来源

本分支沿用原仓库 `LICENSE_STATUS.md` 的项目级状态。仓库所有者尚未为本项目声明统一的开源许可证。本分支不新增许可授权。如需复制、修改、再分发或另作使用，请先向权利人确认。各外部工具、平台和素材仍适用各自的条款。

| 内容 | 来源和范围 |
| --- | --- |
| 场景与代码 | 栖山美术馆为本项目制作。中庭、展厅、路径、庭树、标识、操作面板和碰撞体由项目脚本构建。绘制基础沿用同项目 R12.7 / R12.8 的 DaylightHall 和 Daylight 着色器，人物尺度参考原迷宫。没有复制旧迷宫的场景、第三方素材包或角色。 |
| 图案与文字 | [展画与标识](UnityCanopyCourt/Tools/prints.py)及[面板](UnityCanopyCourt/Tools/card.py)使用程序绘制，局部文字由本机 Microsoft YaHei、Arial Bold、Bahnschrift 等字体渲染。工程使用已绘制的整张 PNG，未包含字体文件或可逐字排版的位图字体。可选重制脚本需要 Pillow 和相应的本机字体，执行会重写对应 PNG，建议在副本中运行。原图和预览无需这些依赖。参见 [Microsoft 字体再分发说明中的游戏及应用图像条目](https://learn.microsoft.com/en-us/typography/fonts/font-faq)。 |
| Unity 依赖 | [包清单](UnityCanopyCourt/Packages/manifest.json)和[锁文件](UnityCanopyCourt/Packages/packages-lock.json)只引用 Unity 内置的 physics、imgui、imageconversion 和 jsonserialize 模块。使用自己的合规 Unity 环境打开。未附编辑器、运行库、预编译播放器或第三方包缓存。 |
| 取景与预览 | 场景图片由本项目 Unity 相机采集。地图依据本项目碰撞体与起点生成。两份 HTML 通过相对路径读取本地资料，不依赖远程字体、地图或视频服务。视频由原始画面编码，未附编码器或解码器。 |
| 运动示例 | 随附调用代码、示例配置、合成轨迹、量测摘要和取景录像。未包含真人记录、数据集、模型参数、模型 SDK、历史运行环境或第三方数据导出。对外部模型的使用需另行具备相应权限。 |

原仓库第三方声明中与 EyeNavGS 等其他项目材料有关的许可不作为本场景的通用许可证。本分支未纳入对应的历史导出。
