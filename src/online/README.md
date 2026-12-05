# 在线数据处理流水线集成测试

将 `src/online/online_pipeline.py` 和 `src/online/test_online_pipeline.py`
复制到项目对应目录。

确认原有三个模块也位于 `src/online/`：
- gdf_replay.py
- online_filter.py
- sliding_window.py

确认数据文件位于：
`data/raw/BCICIV_2a_gdf/A01T.gdf`

在项目根目录、已激活 eegnet311 环境后运行：
`python -m src.online.test_online_pipeline`

测试会将流式流水线产生的每个窗口，与从记录起点开始进行一次性因果滤波得到的参考数据逐窗比较。
窗口索引采用相对于记录起点的左闭右开区间 `[start_sample, end_sample)`。
