# 嵌入式智能视觉辅助系统运行包

打包日期：2026-07-07

本运行包用于 K1 MUSE Pro 板端部署，包含最新版三模型视觉辅助程序、K1 板端运行脚本、离线地图导航占位/路线跟随工具、语音提示资源，以及板端运行需要的模型文件。

## 包含内容

- `app_dual_model.py`：系统主入口。
- `runtime/`、`fusion/`、`backends/`：视频流读取、显示、语音、模型后端、融合决策、状态机和动态调度代码。
- `config/dual_model_fusion_k1_muse_pro.yaml`：K1 MUSE Pro 板端配置，离线地图导航默认关闭。
- `assets/audio_prompts/`：中文播报音频资源和 `manifest.json`。
- `assets/offline_routes/`：预设离线路线数据。
- `tools/offline_route_follower.py`：离线路线状态输出工具。
- `tools/k1_runtime/`：K1 INT8 YOLO worker 源码。
- `board_deploy/k1_muse_pro/`：K1 摄像头、DSI/KMS 显示、音频测试和三模型运行脚本。
- `board_deploy/k1_muse_pro/quant/traffic_crosswalk/traffic_crosswalk_int8.onnx`：交通灯/斑马线 INT8 量化模型。
- `board_deploy/k1_muse_pro/quant/obstacle_yolo/obstacle_yolo_int8.onnx`：障碍物 INT8 量化模型。
- `board_deploy/k1_muse_pro/models/road_segformer/`：道路分割板端 ONNX 模型和配置文件。
- `board_deploy/k1_muse_pro/models/*/labels.txt`：YOLO 类别标签文件。

## 未包含内容

本包不包含原始 `.pt`、`.pth` 训练权重，不包含 FP32 YOLO ONNX 原始导出模型，不包含历史 `outputs/`、交接文档、缓存文件、PYNQ 工程内容、校准图片列表和 x86_64 Valhalla 工具链。

## 板端安装

建议将本目录放在板端：

```bash
/home/sx/assistive_vision_dual_model_app
```

进入目录后执行：

```bash
cd /home/sx/assistive_vision_dual_model_app
bash setup_board_runtime.sh
```

该脚本会把模型复制到运行配置使用的固定路径：

```text
/home/sx/assistive_vision_k1_models
/home/sx/assistive_vision_k1_runtime
```

并尝试编译：

```text
/home/sx/assistive_vision_k1_runtime/src/build/k1_yolo_int8_worker
```

## 运行方式

CSI 摄像头 + DSI/KMS 屏幕三模型运行：

```bash
cd /home/sx/assistive_vision_dual_model_app
bash run_csi_kms.sh
```

启用语音播报：

```bash
ENABLE_AUDIO=1 AUDIO_VOLUME=12 bash run_csi_kms.sh
```

保存短视频：

```bash
SAVE_VIDEO=1 MAX_FRAMES=300 bash run_csi_kms.sh
```

离线地图导航为可选功能。不开启时系统保持原三模型视觉辅助流程；开启后导航语音优先级最低，不抢占红绿灯、障碍物等安全播报。

示例：

```bash
python3 tools/offline_route_follower.py \
  --route assets/offline_routes/named_routes/jingyuanb_to_dongqu_canteen.json \
  --status-json /tmp/nav_status.json

python3 app_dual_model.py \
  --config config/dual_model_fusion_k1_muse_pro.yaml \
  --camera \
  --enable-navigation \
  --target-status-json /tmp/nav_status.json
```

## 注意事项

- 从 SSH 或文本 TTY 启动 `run_csi_kms.sh`，不要从 DSI 桌面终端启动；脚本需要暂停 `gdm` 以接管 KMS 显示。
- 默认摄像头链路面向 CSI；如需改用 USB 摄像头，可通过配置文件或环境变量调整。
- 当前道路分割模型走 CPU ONNX Runtime，交通灯/斑马线和障碍物模型走 K1 INT8 YOLO worker。
