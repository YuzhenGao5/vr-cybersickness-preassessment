# 栖山美术馆 · Canopy Court

![从中庭南口看枫树、一号厅和右侧展板。Unity 的 S07 起始画面](preview/Checks/Views/S07.png)

在一座小美术馆里，换一个起点就能单独试一次找路、辨认入口、靠近停留或按标记变速。默认从上图的中庭南口开始。**每次只选一个起点和一条任务**，不必走完整圈。

[交互起点图](preview/Guide.html) · [静态平面图](preview/Checks/Plan.png) · [全部 23 张取景图](preview/Checks/Views/) · [单独的底层运动调用示例](examples/s07-motion/README.md)

## 先看画面

将这个分支完整下载并解压，双击 [`preview/Guide.html`](preview/Guide.html)。点击地图上的圆点或下方的按钮，查看 11 个起点的初始位置、朝向和第一人称画面。部分位置可切换到转身、移位或地贴变化后的画面。点击画面可看原图。**在 GitHub 上读文档时可以直接看下面的截图**，交互页需在本地浏览器打开，并保留相邻的 `Checks` 目录。

[![交互预览，左侧是可点击的中庭和回廊平面图，右侧是选中起点的画面](preview/Checks/GuidePreview.png)](preview/Guide.html)

最短的试法是始终给同一条任务“找到二号厅”，依次按 `4`、`5`、`6`。对比一开始就看见、需要移位和需要转头的情况。下图均为实际起始画面。

| `4` 入口可见 | `5` 展板遮挡 | `6` 二号厅在画外 |
| --- | --- | --- |
| [![二号厅入口](preview/Checks/Views/S04.png)](preview/Checks/Views/S04.png) | [![展板挡住部分入口](preview/Checks/Views/S05.png)](preview/Checks/Views/S05.png) | [![同一位置转向一号厅](preview/Checks/Views/S06.png)](preview/Checks/Views/S06.png) |

## 在 Unity 里走动

1. 用 **Unity 6000.2.9f1** 打开 [`UnityCanopyCourt/`](UnityCanopyCourt/) 这一层。这里直接包含 `Assets`、`Packages` 和 `ProjectSettings`。项目已保存场景、网格、材质、相机和碰撞体，只引用四个内置模块。
2. 在 Project 窗口打开 [`Assets/Canopy/CanopyCourt.unity`](UnityCanopyCourt/Assets/Canopy/CanopyCourt.unity)。将 Game 视图设为 16:9，点 **Play**，再点击画面让键盘输入生效。
3. 按 `Tab` 打开中文面板并点选起点，也可用主键区数字和 `F2` 直接切换。常规试玩无需模型、Python、原研究工作树或另一个场景。仓库提供 Unity 源工程，不包含编译好的播放器。

| 操作 | 按键 |
| --- | --- |
| 移动与环顾 | `W A S D` 移动，方向键或按住鼠标右键拖动来环顾 |
| 变速与停留 | 左 `Shift` 快走，左 `Ctrl` 慢走，松开移动键原地停留。手动常速、快走、慢走分别为 1.45、2.65、0.55 米/秒 |
| 重复条件 | `R` 复位并保留地贴条件。重新按起点键恢复该点的默认条件 |
| 切换地贴 | `V` 轮换默认、左右对调和空白，每次回到当前起点 |
| 截图与轨迹 | `P` 保存无面板的 960 × 540 PNG，`L` 开始或结束 CSV 记录。复位、换点和切换地贴会另起一段 |
| 退出 | `Esc` 关闭面板，独立播放器中再按可退出。编辑器中再次点击 Play 停止 |

记录写入 Unity 的 `Application.persistentDataPath/Manual`，默认关闭。CSV 分开保存请求位移、实际位移、相机旋转及碰撞标记。可用 [`trace.py`](UnityCanopyCourt/Tools/trace.py) 离线汇总，输入本次自行保存的 CSV。不要把手动记录放进仓库。

## 选择一个短任务

| 起点键 | 给使用者的任务举例 | 操作者可以分别记录 |
| --- | --- | --- |
| [1](preview/Checks/Views/S01.png) | 找到通往指定展厅的通路 | 十字口可直行或转向。观察[西侧](preview/Checks/Views/West.png)和[东侧](preview/Checks/Views/East.png)的次序、首次选择、是否改选 |
| [2](preview/Checks/Views/S02.png) | 前面是墙，找一条可走的路 | 向[左](preview/Checks/Views/T_left.png)或[右](preview/Checks/Views/T_right.png)寻找通道的过程 |
| [3](preview/Checks/Views/S03.png) | 离开尽头画廊，返回岔口 | [转身后](preview/Checks/Views/S03_out.png)的折返方向。若要考察记忆，需要在同一段中保留到访历史，再观察重访时的选择 |
| 4、5、6 | 找到二号厅，报告看到什么，再决定是否进入 | 4 与 6 同点异向，5 可[移位再看](preview/Checks/Views/S05_clear.png)。分别记录转头、移位、报告和穿过入口。门廊常开 |
| [7](preview/Checks/Views/S07.png) | 走近庭树，停下，面向树并停留 | 实际速度、距离、镜头方向和持续时间。与撞上树池后的被迫停止分开 |
| [8](preview/Checks/Views/S08.png)、[9](preview/Checks/Views/S09.png) | 看到地贴后按给定规则调整速度 | 优先在同一侧比较默认、[对调](preview/Checks/Views/S08_swap.png)、[空白](preview/Checks/Views/S08_plain.png)。地贴不会自动改变速度 |
| [0](preview/Checks/Views/S10.png)、[F2](preview/Checks/Views/S11.png) | 从一号厅经过中庭去二号厅，或反向行走 | 离厅、进入中庭、换厅可分别记录。`0` 是 S10，`F2` 是 S11 |

平面图和坐标用于选条件与复核，测试视觉判断时只给必要的任务和规则。场景不自动选择路线或判定成功。镜头方向本身无法说明是否看懂、注视或记住。实际任务用时和评价阈值需要另测。

## 空间与接口

中庭南口为原点，+Z 向北，+X 向东，场景约定 1 单位为 1 米。铺地外包络 **21.2 × 20.5 米**，角色中心还需给半径 0.50 米的碰撞胶囊留出空间。眼高 1.65 米，垂直视场 65°。

- 8 × 8 米中庭的西、东两侧各设一间约 5 × 6 米展厅，门廊净宽 2.2 米。两厅经中庭互通，也各有侧廊。
- 南口连到十字回廊，主回廊净宽约 2.6 米。沿东西两侧步道可回到展厅，向南到迎墙岔路，再向西进入约 5.2 米的尽头画廊。
- [CourtRig](UnityCanopyCourt/Assets/Canopy/Runtime/CourtRig.cs) 负责第一人称相机和 CharacterController。[SlotDriver](UnityCanopyCourt/Assets/Canopy/Runtime/SlotDriver.cs) 供外部主机使用，接收每 20 ms 的世界 XZ **位移**，每 27 ms 采样相机。复位后需新建驱动实例。手动 Play 不会启动模型。

### 示例与复核

**[S07 底层运动示例](examples/s07-motion/README.md)** 只走一小段、转一个小弯。可直接看 [第一人称视频](examples/s07-motion/media/walk.mp4) 或在本地打开 [同步轨迹回看页](examples/s07-motion/review.html)。示例的模型调用、已验证范围和缺失依赖单独说明。未接入晕动模型。

在 Windows 本机用 Unity 6000.2.9f1 验证了 11 个起点、短路线、阻挡和侧滑、视线条件、地贴切换及位移回读。105 项编辑器检查通过，Windows 播放器的 11 张起始画面与编辑器一致。场景取景、碰撞和操作检查不代表自主导航或真人效果。

可选复核使用 Windows 构建支持，在本分支根目录用 PowerShell 7 运行下列命令。脚本在临时副本里验证并构建，不会改写当前打开的场景。若编辑器不在默认位置，用 `-Editor` 指定本机的 Unity 可执行文件。若有 Python 3，还会检查合成测试轨迹和可走区域。

```powershell
.\UnityCanopyCourt\Tools\verify.ps1 -Rebuild
```

素材与代码的来源、可选工具以及许可范围见 [许可与来源说明](LICENSE_STATUS.md)。
