from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

from src.data.neuracle_source import NeuracleSource
from src.models.subject_model_manager import SubjectModelManager
from src.online.online_pipeline import OnlinePipeline


class AcquisitionWorker(QtCore.QThread):
    status = QtCore.pyqtSignal(str)
    samples = QtCore.pyqtSignal(object)
    prediction = QtCore.pyqtSignal(str)
    completed = QtCore.pyqtSignal(str)

    def __init__(self, subject_id, session, output_root, settings, model_root=None, parent=None):
        super().__init__(parent)
        self.subject_id, self.session = subject_id, session
        self.output_root, self.settings, self.model_root = Path(output_root), settings, model_root
        self._stop_requested = False
        self.source = None

    def request_stop(self):
        self._stop_requested = True
        if self.source is not None:
            self.source.stop()

    def run(self):
        source = None
        epochs, labels, events = [], [], []
        try:
            source = NeuracleSource.from_jellyfish(
                host=self.settings["host"], port=self.settings["port"],
                sfreq=self.settings["input_sfreq"], output_sfreq=self.settings["output_sfreq"],
                buffer_seconds=self.settings["buffer_seconds"],
                trigger_name=self.settings.get("trigger_name") or None,
                trigger_index=self.settings.get("trigger_index"),
                ch_names=self.settings.get("eeg_channels"),
                event_mapping={1: 769, 2: 770}, read_timeout=10,
            )
            self.source = source
            self.status.emit(f"已连接：{len(source.ch_names)} EEG 通道，{source.sfreq:g} Hz")
            pipeline = OnlinePipeline(n_channels=len(source.ch_names), sfreq=source.sfreq,
                                      subject_id=self.subject_id, implicit_trial_start=True)
            engine = None
            if self.model_root:
                engine = SubjectModelManager(self.model_root).load(
                    self.subject_id, ch_names=source.ch_names, sfreq=source.sfreq)
            while not self._stop_requested:
                chunk = source.read_chunk()
                if chunk is None:
                    break
                events.extend(chunk["all_events"])
                self.samples.emit(chunk["data"][:min(4, len(source.ch_names)), -500:])
                result = pipeline.process_chunk(chunk)
                for epoch in result["epochs"]:
                    epochs.append(epoch.data.astype(np.float32))
                    labels.append(epoch.label)
                    if engine:
                        pred = engine.predict(epoch)
                        self.prediction.emit(
                            f"Trial {epoch.trial_id}: {pred['predicted_class']}  "
                            f"置信度 {pred['confidence']:.3f}  {pred['inference_ms']:.2f} ms")
            output_dir = self.output_root / "subjects" / self.subject_id / self.session
            output_dir.mkdir(parents=True, exist_ok=True)
            if epochs:
                path = output_dir / f"{self.subject_id}_{self.session}_processed.npz"
                np.savez_compressed(path, X=np.stack(epochs), y=np.asarray(labels, dtype=np.int64),
                                    sfreq=source.sfreq, ch_names=np.asarray(source.ch_names),
                                    event_labels=np.asarray(["Left Hand", "Right Hand"]),
                                    subject_id=np.asarray(self.subject_id), session=np.asarray(self.session),
                                    events_json=np.asarray(json.dumps(events, ensure_ascii=False)))
                self.completed.emit(f"采集完成：保存 {len(epochs)} 个 Trial 到 {path}")
            else:
                self.completed.emit("采集已停止，未提取到完整 Trial；请检查 Trigger 和任务时序。")
        except Exception as exc:
            self.status.emit(f"采集错误：{exc}")
        finally:
            if source is not None:
                source.close()


class AcquisitionWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("MI EEG 采集与在线识别")
        self.resize(1150, 760)
        self.worker = None
        self._build_ui()

    def _build_ui(self):
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QVBoxLayout(root)
        form = QtWidgets.QFormLayout()
        self.subject = QtWidgets.QLineEdit("A01")
        self.session = QtWidgets.QLineEdit("session_01")
        self.host = QtWidgets.QLineEdit("127.0.0.1")
        self.port = QtWidgets.QSpinBox(); self.port.setRange(1, 65535); self.port.setValue(8712)
        self.input_rate = QtWidgets.QSpinBox(); self.input_rate.setRange(1, 10000); self.input_rate.setValue(1000)
        self.output_rate = QtWidgets.QSpinBox(); self.output_rate.setRange(1, 2000); self.output_rate.setValue(250)
        self.trigger = QtWidgets.QLineEdit("TRG")
        self.channels = QtWidgets.QLineEdit("")
        self.model_root = QtWidgets.QLineEdit("")
        form.addRow("受试者 ID", self.subject); form.addRow("Session", self.session)
        form.addRow("Jellyfish 地址", self.host); form.addRow("端口", self.port)
        form.addRow("输入采样率", self.input_rate); form.addRow("输出采样率", self.output_rate)
        form.addRow("Trigger 通道名（可留空）", self.trigger)
        form.addRow("EEG 通道名（逗号分隔，可留空）", self.channels)
        form.addRow("在线模型目录（留空只采集）", self.model_root)
        layout.addLayout(form)
        buttons = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("连接并开始采集")
        self.stop_button = QtWidgets.QPushButton("停止并保存"); self.stop_button.setEnabled(False)
        buttons.addWidget(self.start_button); buttons.addWidget(self.stop_button)
        layout.addLayout(buttons)
        self.status_label = QtWidgets.QLabel("未连接")
        self.result_label = QtWidgets.QLabel("预测结果：—")
        layout.addWidget(self.status_label); layout.addWidget(self.result_label)
        self.plot = pg.PlotWidget(title="EEG 实时波形（最多显示前四个选定通道）")
        self.plot.addLegend(); self.plot.setLabel("bottom", "样本")
        self.curves = [self.plot.plot(pen=pg.intColor(i), name=f"EEG {i+1}") for i in range(4)]
        layout.addWidget(self.plot, 1)
        self.start_button.clicked.connect(self.start_acquisition)
        self.stop_button.clicked.connect(self.stop_acquisition)

    def start_acquisition(self):
        if not self.subject.text().strip() or not self.session.text().strip():
            self.status_label.setText("请填写受试者 ID 和 Session")
            return
        channel_names = [x.strip() for x in self.channels.text().split(",") if x.strip()]
        settings = {"host": self.host.text().strip(), "port": self.port.value(),
                    "input_sfreq": self.input_rate.value(), "output_sfreq": self.output_rate.value(),
                    "buffer_seconds": 5, "trigger_name": self.trigger.text().strip(),
                    "trigger_index": None, "eeg_channels": channel_names or None}
        self.worker = AcquisitionWorker(self.subject.text().strip(), self.session.text().strip(),
                                        Path("data"), settings,
                                        self.model_root.text().strip() or None, self)
        self.worker.status.connect(self.status_label.setText)
        self.worker.completed.connect(self.status_label.setText)
        self.worker.samples.connect(self.update_plot)
        self.worker.prediction.connect(self.result_label.setText)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()
        self.start_button.setEnabled(False); self.stop_button.setEnabled(True)

    @QtCore.pyqtSlot(object)
    def update_plot(self, block):
        for i, curve in enumerate(self.curves):
            curve.setData(block[i] if i < len(block) else np.zeros(0))

    def stop_acquisition(self):
        if self.worker:
            self.worker.request_stop()
            self.status_label.setText("正在停止并保存…")
            self.stop_button.setEnabled(False)

    def on_worker_finished(self):
        self.start_button.setEnabled(True); self.stop_button.setEnabled(False)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.request_stop(); self.worker.wait(12000)
        event.accept()
