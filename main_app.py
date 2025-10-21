import sys, os, subprocess, json
from pathlib import Path
from PySide6.QtWidgets import QApplication, QWidget, QPushButton, QLabel, QHBoxLayout, QVBoxLayout, QFileDialog, QTextEdit
from PySide6.QtCore import Qt, QObject, Signal, QThread

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas

HERE=Path(__file__).resolve().parent
SEED=HERE/"seeds"/"gdm_sample.mp4"
SESS=HERE/"sessions"
SESS.mkdir(exist_ok=True)
PYEXE=sys.executable

class Worker(QObject):
    """
    A worker object that runs the analysis script in a separate process.
    Communicates with the main thread via signals.
    """
    finished = Signal(int, str)  # Emits return code and output text
    error = Signal(str)          # Emits error messages

    def __init__(self, video_path, signal_out_path):
        super().__init__()
        self.video_path = video_path
        self.signal_out_path = signal_out_path

    def run(self):
        """
        Executes the analysis script and emits the 'finished' or 'error' signal.
        """
        try:
            script_path = str(HERE / "rppg_hrv_pipeline" / "process_video.py")
            cmd = [PYEXE, script_path, self.video_path, "--out_signal", self.signal_out_path]
            p = subprocess.run(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            self.finished.emit(p.returncode, p.stdout)
        except Exception as e:
            self.error.emit(str(e))

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HRV Analysis")
        self.video=str(SEED)
        self.l_video=QLabel(self.video)
        b_pick=QPushButton("Choose Video"); b_pick.clicked.connect(self.pick_video)

        self.b_analyze=QPushButton("Analyze HRV from Video"); self.b_analyze.clicked.connect(self.do_analyze)

        self.status=QLabel("Ready"); self.status.setWordWrap(True)
        self.out=QTextEdit(""); self.out.setReadOnly(True); self.out.setStyleSheet("font-family: Menlo, monospace;")

        # Matplotlib widget
        self.figure = plt.figure()
        self.canvas = FigureCanvas(self.figure)

        top=QHBoxLayout()
        top.addWidget(QLabel("Video:")); top.addWidget(self.l_video,1); top.addWidget(b_pick)

        btns=QHBoxLayout()
        btns.addWidget(self.b_analyze)

        root=QVBoxLayout()
        root.addLayout(top)
        root.addLayout(btns)
        root.addWidget(self.status)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.canvas, 2)
        main_layout.addWidget(self.out, 1)
        root.addLayout(main_layout)

        self.setLayout(root)
        self.resize(1200, 600)

    def pick_video(self):
        p,_=QFileDialog.getOpenFileName(self,"Pick video", str(HERE), "Video (*.mp4 *.mov)")
        if p:
            self.video=p; self.l_video.setText(self.video)

    def do_analyze(self):
        self.status.setText("Analyzing...")
        self.out.clear()

        # Display a loading message in the plot area
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.text(0.5, 0.5, 'Analyzing, please wait...', ha='center', va='center')
        self.canvas.draw()

        self.b_analyze.setEnabled(False) # Disable button

        signal_out_path = str(SESS / "signal_data.json")

        # Create a thread and worker
        self.thread = QThread()
        self.worker = Worker(self.video, signal_out_path)
        self.worker.moveToThread(self.thread)

        # Connect signals and slots
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.handle_analysis_finished)
        self.worker.error.connect(self.handle_analysis_error)

        # Start the thread
        self.thread.start()

    def handle_analysis_finished(self, rc, out):
        """Handle the 'finished' signal from the worker."""
        if rc == 0:
            self.status.setText("Analysis Complete")
            self.parse_and_display_results(out)
            self.plot_signal(str(SESS / "signal_data.json"))
        else:
            self.status.setText(f"Error (Code: {rc})")
            self.out.setText(out)

        self.cleanup_thread()

    def handle_analysis_error(self, error_message):
        """Handle the 'error' signal from the worker."""
        self.status.setText("An error occurred")
        self.out.setText(error_message)
        self.cleanup_thread()

    def cleanup_thread(self):
        """Clean up the thread and re-enable the button."""
        self.thread.quit()
        self.thread.wait()
        self.b_analyze.setEnabled(True)

    def parse_and_display_results(self, output_text):
        time_domain_features, freq_domain_features = {}, {}
        in_time, in_freq = False, False
        for line in output_text.splitlines():
            line = line.strip()
            if not line: continue
            if "Time Domain" in line: in_time, in_freq = True, False; continue
            if "Frequency Domain" in line: in_time, in_freq = False, True; continue
            if in_time:
                try: k, v = line.split(':', 1); time_domain_features[k.strip()] = v.strip()
                except ValueError: pass
            elif in_freq:
                try: k, v = line.split(':', 1); freq_domain_features[k.strip()] = v.strip()
                except ValueError: pass

        display_text = "--- HRV Analysis Results ---\n\n"
        display_text += "**Time Domain Features:**\n"
        for k, v in time_domain_features.items(): display_text += f"- {k}: {v}\n"
        display_text += "\n**Frequency Domain Features:**\n"
        for k, v in freq_domain_features.items(): display_text += f"- {k}: {v}\n"
        self.out.setMarkdown(display_text)

    def plot_signal(self, signal_path):
        try:
            with open(signal_path, 'r') as f: data = json.load(f)
            signal, peaks, fps = data['signal'], data['peaks'], data['fps']
            time = np.arange(len(signal)) / fps

            ax = self.figure.add_subplot(111)
            ax.plot(time, signal, label='Filtered PPG Signal')
            ax.plot(time[peaks], np.array(signal)[peaks], 'ro', label='Detected Peaks')
            ax.set_title('Filtered PPG Signal with Detected Peaks')
            ax.set_xlabel('Time (s)'); ax.set_ylabel('Amplitude')
            ax.legend(); ax.grid(True)
            self.canvas.draw()
        except Exception as e:
            self.status.setText(f"Error plotting signal: {e}")

def main():
    app=QApplication(sys.argv)
    w=App(); w.show()
    sys.exit(app.exec())

if __name__=="__main__":
    main()
