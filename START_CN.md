# MixTriad 1.1.2 Python 修订版

本包基于 [v1.1.2](https://github.com/YanjinLyu/mixtriad/tree/v1.1.2)。软件版本号沿用 1.1.2。复现本次更新请下载对应提交的源码，原有标签指向更新前的代码。浏览器 Studio 保留原版。先读本文，再按需查看 docs/input_handling.md。

## 安装与运行

在解压目录打开终端，最低支持 Python 3.10，复现实验建议使用 Python 3.12。创建独立环境后，按系统激活。

```bash
python -m venv .venv
```

Windows CMD 执行 `.venv\Scripts\activate.bat`。macOS 或 Linux 执行 `source .venv/bin/activate`。以下命令安装软件和 XGBoost、Optuna，首次获取依赖需要联网。

```bash
python -m pip install ".[boost,tune]"
mixtriad selfcheck
mixtriad run examples/misinfo_config.yaml --outdir my_run
```

若需要在 Linux x86_64、Python 3.12 上尽量复现本次实验，使用新虚拟环境，把上述安装命令换成下面两条。从仓库根目录安装本版本。请在项目根目录运行示例。

```bash
python -m pip install -r validation/requirements-linux-py312.txt
python -m pip install --no-deps .
```

## 如何配置自己的数据

复制 examples/misinfo_config.yaml，按实际情况替换 data、outcome、antecedents、controls 等字段，使用新输出目录。

```yaml
missing: drop
categorical: [topic_category]
category_sets: {}
```

- missing 默认 drop。只检查结果、前因和控制变量。先统一剔除缺失、空白或非有限数值的行，再进入所有分析阶段。preprocessing.json 提供每列异常数、剔除总行数及保留样本数。同一行可有多个异常。若不允许自动删除，请改成 missing: error。该模式遇到缺失就停止。软件不自动插补，完整案例法可能引入偏差。
- 在 categorical 中声明名义型变量，即便其类别使用数字编码。回归使用参照组编码。预测模型在每个训练折内独热编码，验证集或测试集中未见过的类别编码为全零。置换原始变量后再转换，输出一项整体重要性。
- 未做集合定义的名义变量仍参与回归和预测，默认不进入 fsQCA 的肘部筛选。查看 stage2_importance.csv 的 qca_eligible 列。需要纳入时，依据理论指定集合成员。例如将 category_sets 改为 `category_sets: {topic_category: [1, 3]}`，则第 1 和第 3 类隶属度为 1，其他为 0。该例只说明语法。文字类别使用与数据一致的字符串。定义集合后仍须通过重要性筛选。若没有合格条件，程序会提示并停止。
- 原始数据中的非法数字文本、无效对数输入、无完整行或无效集合定义将触发明确报错。独立调用校准、必要性、真值表与最小化函数时也会检查数据。已有的手工编码一致性工具仍允许缺失编码。

## 检查实验结果

examples/demo_out 是五次划分、每次 15 trials 的完整示例。validation/recheck.csv 是八个单次划分诊断，固定种子 42。两套结果的统计口径不同。运行以下命令可复查，最后一条将重新生成 recheck.csv。

```bash
python -m pip install pytest hypothesis
python -m pytest tests -q
python validation/recheck.py
```

复测中，给 creator_reach 引入 19 或 39 个缺失值后分别保留 369、349 行。主题类别和结果各缺 19 行的单列测试都保留 369 行。三列各缺 19 行时共剔除 51 行，保留 337 行。全部真值表均无失效行。以同一随机划分比较原数字类别、字符串及置换编号时，RMSE 均为 0.954（保留三位小数），入选条件一致。


复现实验见 [validation/README.md](validation/README.md)。
