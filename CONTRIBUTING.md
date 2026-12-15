# 贡献指南

本项目欢迎广大开发者体验并参与贡献，在参与社区贡献之前。请参见[cann-community](https://atomgit.com/cann/community)了解行为准则，进行CLA协议签署，了解源码仓的贡献流程。

开发者准备本地代码与提交PR时需要重点关注如下几点：

1. 提交PR时，请按照PR模板仔细填写本次PR的业务背景、目的、方案等信息。
2. 若您的修改不是简单的bug修复，而是涉及到新增特性、新增接口、新增配置参数或者修改代码流程等，请务必先通过Issue进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为"简单的bug修复"，亦可通过提交Issue进行方案讨论。
3. 提交前请安装 pre-commit 以启用本地 commit 检查钩子（格式检查与开源许可证合规检查 OAT，均为零重量依赖的静态检查）：`pip install pre-commit && pre-commit install`。宿主测试与 bash 打包回归不挂在 pre-commit 上，本地请通过 `bash scripts/ci/run_host_ut.sh`（或 `./build.sh --run`）执行。


开发者贡献场景主要包括：

## 一、贡献新算子

如果您有全新的算子希望基于 NPU 进行设计与实现，欢迎在 Issue 中提出您的想法与设计方案。完整的贡献流程如下：

### 新增 Issue，创建需求

新建 `Requirement|需求建议` 类 Issue，并在其中说明新增算子的设计方案。

Issue 需包含以下内容：

- **背景信息**
- **价值/作用**
- **设计方案**

同时，请在提交的 Issue 中评论`/assign @yourself` 认领该任务。

### 需求评审

Sig组将指派Committer对您提交的 Issue 进行评审并给出修改意见。请在完成修改后，于 Issue 中@对应Committer。

若需求被接纳，sig成员将为您分配合适的算子分类路径，以便您将贡献的算子提交至对应目录。

### 提交 PR

算子交付件如下：

```
src                                      # 算子源码目录
├── ${op_name}                           # 算子名
│   ├── ${op_name}_kernel.cpp            # 算子实现文件
│   ├── ${op_name}_host.cpp              # Host侧代码
│   ├── arch35/                          # Ascend950特有实现
│   │   └── ${op_name}_struct.h          # 算子结构定义
│   └── tests
│       ├── test_${op_name}.cpp          # 算子测试文件
├── CMakeLists.txt                       # 算子编译配置文件
├── README.md                            # 算子README文档
```

代码上库要求：
- 代码交付件：需包含算子实现、算子测试文件、算子README文档（文档中说明算子提交人、功能、参数说明）
- 是否签署 CLA
- PR 是否已关联对应 Issue
- 代码是否符合《[C++ 编程规范](https://atomgit.com/cann/community/blob/master/contributor/coding-standards/C++%20Coding%20standards.md)》
- 代码是否编译通过

### CI门禁

通过评论 `compile` 指令触发开源仓门禁，并依据 CI 检测结果进行修改，目前CI门禁包含以下检查项：
- 代码编译
- 静态检查（如涉及codecheck误报，请提交给sig成员屏蔽）
- UT测试
- 冒烟测试

门禁通过后，请在关联的 Issue 中@指派的Committer。

### Committer检视

Committer检视后将反馈检视意见，请完成所有修改后@指派的Committer。

### Maintainer检视合入

Committer 检视通过后，标注 `/lgtm`标签。Maintainer 将在1天内进行最终审核，确认无问题后，将标注 `/approve` 标签合入PR。


## 二、算子Bug修复

如果您在本项目中发现了某些算子Bug，希望对其进行修复，欢迎您新建Issue进行反馈和跟踪处理。

您可以按照[提交Issue/处理Issue任务](https://atomgit.com/cann/community#提交Issue处理Issue任务)指引新建 `Bug-Report|缺陷反馈` 类Issue对Bug进行描述，然后在评论框中输入"/assign"或"/assign @yourself"，将该Issue分配给您进行处理。

## 三、算子优化

如果您对本项目中某些算子实现有泛化性增强/性能优化思路，希望着手实现这些优化点，欢迎您对算子进行优化贡献。

您可以按照[提交Issue/处理Issue任务](https://atomgit.com/cann/community#提交Issue处理Issue任务)指引新建 `Requirement|需求建议` 类Issue对优化点进行说明，并提供您的设计方案，
然后在评论框中输入"/assign"或"/assign @yourself"，将该Issue分配给您进行跟踪优化。

## 四、文档纠错

如果您在本项目中发现某些算子文档描述错误，欢迎您新建Issue进行反馈和修复。

您可以按照[提交Issue/处理Issue任务](https://atomgit.com/cann/community#提交Issue处理Issue任务)指引新建 `Documentation|文档反馈` 类Issue指出对应文档的问题，然后在评论框中输入"/assign"或"/assign @yourself"，将该Issue分配给您纠正对应文档描述。

## 五、帮助解决他人Issue

如果社区中他人遇到的问题您有合适的解决方法，欢迎您在Issue中发表评论交流，帮助他人解决问题和痛点，共同优化易用性。

如果对应Issue需要进行代码修改，您可以在Issue评论框中输入"/assign"或"/assign @yourself"，将该Issue分配给您，跟踪协助解决问题。
