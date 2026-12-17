import sys
import json
import pickle
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import cv2
try:
    import tifffile
except ImportError:
    tifffile = None
try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None
import ctypes
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)
except Exception:
    pass

from pathlib import Path
from skimage import io, filters, morphology, segmentation, feature, measure
from scipy import ndimage as ndi
from readlif.reader import LifFile
from sklearn.ensemble import RandomForestClassifier
from openpyxl.styles import Font, PatternFill, Alignment

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QCheckBox, QSpinBox, QDoubleSpinBox,
    QGroupBox, QMessageBox, QListWidget, QListWidgetItem,
    QAbstractItemView, QSlider, QComboBox, QDialog, QLineEdit,
    QDialogButtonBox, QScrollArea, QShortcut, QTabWidget, QTextBrowser,
    QTextEdit, QFrame, QTableWidget, QTableWidgetItem, QHeaderView, QSplitter
)
from PyQt5.QtCore import Qt, QSize, QObject, QEvent
from PyQt5.QtGui import QImage, QPixmap, QIcon, QKeySequence, QColor

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.widgets import EllipseSelector, PolygonSelector
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree
from scipy import stats


# =============================================================================
# DEFAULT CREDITS & WELCOME SCREEN CONFIGURATION (EDITABLE ALSO FROM UI)
# =============================================================================
DEFAULT_DEVELOPER_NAME = "Davide Lattanzi (University of Urbino Carlo Bo)"
DEFAULT_COLLABORATORS = (
    "• Stefano Sartini (University of Urbino Carlo Bo)\n"
    "• Ludovica Montesi (University of Urbino Carlo Bo)\n"
    "• Alice Sartini (University of Urbino Carlo Bo)\n"
    "• Giulia Api (University of Urbino Carlo Bo)\n"
    "• Irene Zanchini (University of Urbino Carlo Bo)\n"
    "• Riham Osman (University of Urbino Carlo Bo)\n"
    "• Sara Salucci (University of Bologna)\n"
    "• Michele Menotta (University of Urbino Carlo Bo)\n"
    "• Rossana Rauti (University of Urbino Carlo Bo)"
)
WELCOME_CONFIG_PATH = Path.home() / ".dlfluoresencequantifier_welcome.json"


# =============================================================================
# WELCOME / PRESENTATION SCREEN DIALOG (FULLSCREEN, REPRESENTATIVE IMAGE ONLY)
# =============================================================================
class WelcomeScreenDialog(QDialog):
    """Initial fullscreen presentation screen with Developer/Collaborators, Key Features, and a single representative image."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DLFluoresenceQuantifier — Welcome & Overview")
        self.setWindowFlags(self.windowFlags() | Qt.WindowMaximizeButtonHint | Qt.WindowMinimizeButtonHint)

        self.config = self.load_welcome_config()
        self.overview_pixmap = None

        self.init_ui()
        self.load_initial_overview_image()

    def load_welcome_config(self):
        if WELCOME_CONFIG_PATH.exists():
            try:
                with open(WELCOME_CONFIG_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "developer": DEFAULT_DEVELOPER_NAME,
            "collaborators": DEFAULT_COLLABORATORS,
            "overview_image_path": "",
        }

    def save_welcome_config(self):
        try:
            self.config["developer"] = self.edit_developer.text().strip() or DEFAULT_DEVELOPER_NAME
            self.config["collaborators"] = self.edit_collaborators.toPlainText().strip()
            with open(WELCOME_CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def init_ui(self):
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        # Top Banner
        banner = QFrame()
        banner.setStyleSheet("""
            QFrame {
                background-color: #1f4e78;
                border-radius: 6px;
                padding: 8px 14px;
            }
        """)
        banner_layout = QHBoxLayout(banner)
        lbl_title = QLabel("DLFluoresenceQuantifier")
        lbl_title.setStyleSheet("color: white; font-size: 22px; font-weight: bold;")
        lbl_sub = QLabel("Quantitative Microscopy, Morpho-Template Nuclei AI & Colocalization Suite")
        lbl_sub.setStyleSheet("color: #cfd8dc; font-size: 13.5px;")
        banner_layout.addWidget(lbl_title)
        banner_layout.addStretch()
        banner_layout.addWidget(lbl_sub)
        root_layout.addWidget(banner)

        # Main Body
        body_layout = QHBoxLayout()
        body_layout.setSpacing(12)
        root_layout.addLayout(body_layout, stretch=1)

        # ---------------------------------------------------------------------
        # LEFT COLUMN: DEVELOPER, COLLABORATORS & KEY FEATURES
        # ---------------------------------------------------------------------
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFixedWidth(395)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        body_layout.addWidget(left_scroll)

        left_card = QWidget()
        left_card.setStyleSheet("""
            QWidget {
                background-color: #252526;
                color: #E0E0E0;
                font-size: 12px;
            }
            QGroupBox {
                font-size: 12.5px;
                font-weight: bold;
                color: #90CAF9;
                border: 1px solid #3C3C3C;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: #1E1E1E;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(8, 8, 8, 8)
        left_col.setSpacing(10)
        left_scroll.setWidget(left_card)

        grp_dev = QGroupBox("Lead Developer")
        dev_layout = QVBoxLayout()
        self.edit_developer = QLineEdit()
        self.edit_developer.setText(self.config.get("developer", DEFAULT_DEVELOPER_NAME))
        self.edit_developer.setPlaceholderText("Enter Developer Name...")
        self.edit_developer.setStyleSheet(
            "font-size: 13.5px; font-weight: bold; color: #90CAF9; padding: 6px; "
            "border: 1px solid #3C3C3C; border-radius: 4px; background-color: #121212;"
        )
        self.edit_developer.textChanged.connect(self.save_welcome_config)
        dev_layout.addWidget(self.edit_developer)
        grp_dev.setLayout(dev_layout)
        left_col.addWidget(grp_dev)

        grp_collab = QGroupBox("Collaborators & Contributors")
        collab_layout = QVBoxLayout()
        self.edit_collaborators = QTextEdit()
        self.edit_collaborators.setPlainText(self.config.get("collaborators", DEFAULT_COLLABORATORS))
        self.edit_collaborators.setPlaceholderText("Add collaborator names and affiliations...")
        self.edit_collaborators.setFixedHeight(115)
        self.edit_collaborators.setStyleSheet(
            "font-size: 12px; color: #E0E0E0; padding: 5px; "
            "border: 1px solid #3C3C3C; border-radius: 4px; background-color: #121212;"
        )
        self.edit_collaborators.textChanged.connect(self.save_welcome_config)
        collab_layout.addWidget(self.edit_collaborators)
        grp_collab.setLayout(collab_layout)
        left_col.addWidget(grp_collab)

        grp_feat = QGroupBox("Main Software Features")
        feat_layout = QVBoxLayout()
        feat_browser = QTextBrowser()
        feat_browser.setFrameShape(QFrame.NoFrame)
        feat_browser.setStyleSheet("background-color: #1E1E1E; color: #E0E0E0; font-size: 12px; line-height: 1.45;")
        feat_browser.setHtml("""
        <ul style="margin-left: -16px; margin-top: 2px;">
            <li style="margin-bottom: 6px;"><b>Multi-Format Microscopy Import:</b> Direct extraction of Leica <code>.lif</code> series, multichannel stacks (8/12/16-bit), and separate single-channel merges (Fluorescence + Brightfield).</li>
            <li style="margin-bottom: 6px;"><b>Raw Bit-Depth Quantification:</b> Computes Area %, Mean Intensity, Integrated Density (IntDen), and CTCF on untouched raw detector values with automatic saturation alerts.</li>
            <li style="margin-bottom: 6px;"><b>Spatial ROIs &amp; Artifact Exclusion:</b> Interactive Circle/Ellipse and Freehand tools to target specific regions and exclude debris or folds.</li>
            <li style="margin-bottom: 6px;"><b>Morpho-Template Nuclei AI &amp; Watershed:</b> Learns nuclear chromatin granularity, Hessian blob geometry, and visual templates (Fluorescence &amp; Brightfield) with Area and Circularity filters.</li>
            <li style="margin-bottom: 6px;"><b>Independent Per-Channel Thresholds:</b> Separate locked thresholds for Red, Green, and Blue channels with real-time Magenta overlay preview.</li>
            <li style="margin-bottom: 6px;"><b>Colocalization &amp; Double-Labeling:</b> Computes Double-Positive Area %, Manders M1/M2 coefficients, Pearson's <i>r</i>, and double-positive nuclei counts with Cyan preview.</li>
            <li style="margin-bottom: 6px;"><b>Nuclear Foci &amp; DNA Damage Suite (Focinator-Style):</b> Single-nucleus detection and colocalization of Green &amp; Red DNA damage foci (&gamma;H2AX, 53BP1, RAD51), nuclear morphometry (Area, Circularity, Solidity, DAPI content), interactive X/Y scatter plots, and multi-page PDF/Excel reporting.</li>
            <li style="margin-bottom: 2px;"><b>Session Persistence &amp; Excel Reporting:</b> Full project save/reload (<code>.cfq</code>), reusable AI models (<code>.aim</code>), and formatted multi-sheet Excel export (<code>.xlsx</code>).</li>
        </ul>
        """)
        feat_layout.addWidget(feat_browser)
        grp_feat.setLayout(feat_layout)
        left_col.addWidget(grp_feat, stretch=1)

        # ---------------------------------------------------------------------
        # CENTER AREA: REPRESENTATIVE IMAGE ONLY
        # ---------------------------------------------------------------------
        center_box = QGroupBox("Representative Overview Image")
        center_box.setStyleSheet("""
            QGroupBox {
                font-size: 13px;
                font-weight: bold;
                color: #90CAF9;
                border: 1px solid #3C3C3C;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: #252526;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """)
        center_layout = QVBoxLayout(center_box)
        center_layout.setSpacing(8)

        img_bar = QHBoxLayout()
        self.lbl_img_info = QLabel("No representative image loaded yet.")
        self.lbl_img_info.setStyleSheet("color: #B0BEC5; font-size: 12px; font-weight: normal;")

        btn_load_img = QPushButton("Load Representative Image...")
        btn_load_img.setStyleSheet("background-color: #00695c; color: white; font-weight: bold; padding: 6px 14px;")
        btn_load_img.clicked.connect(self.browse_overview_image)

        btn_clear_img = QPushButton("Clear Image")
        btn_clear_img.setStyleSheet("padding: 6px 12px;")
        btn_clear_img.clicked.connect(self.clear_overview_image)

        img_bar.addWidget(self.lbl_img_info)
        img_bar.addStretch()
        img_bar.addWidget(btn_load_img)
        img_bar.addWidget(btn_clear_img)
        center_layout.addLayout(img_bar)

        self.lbl_overview_canvas = QLabel("Click 'Load Representative Image...' above to display your figure.")
        self.lbl_overview_canvas.setAlignment(Qt.AlignCenter)
        self.lbl_overview_canvas.setMinimumSize(640, 480)
        self.lbl_overview_canvas.setStyleSheet(
            "background-color: #161b22; color: #90a4ae; font-size: 14px; "
            "border: 1px solid #b0bec5; border-radius: 6px;"
        )
        center_layout.addWidget(self.lbl_overview_canvas, stretch=1)

        body_layout.addWidget(center_box, stretch=1)

        # ---------------------------------------------------------------------
        # BOTTOM ACTION BAR
        # ---------------------------------------------------------------------
        bottom_bar = QHBoxLayout()

        btn_open_guide = QPushButton("Open User Guide && Parameter Manual")
        btn_open_guide.setStyleSheet(
            "background-color: #1565c0; color: white; font-weight: bold; font-size: 12.5px; padding: 8px 16px;"
        )
        btn_open_guide.clicked.connect(self.open_guide)

        btn_start = QPushButton("Launch DLFluoresenceQuantifier  ->")
        btn_start.setStyleSheet(
            "background-color: #2e7d32; color: white; font-weight: bold; font-size: 14px; padding: 9px 26px; border-radius: 5px;"
        )
        btn_start.clicked.connect(self.accept_and_launch)

        bottom_bar.addWidget(btn_open_guide)
        bottom_bar.addStretch()
        bottom_bar.addWidget(btn_start)
        root_layout.addLayout(bottom_bar)

    def load_initial_overview_image(self):
        saved_img = self.config.get("overview_image_path", "")
        if saved_img and Path(saved_img).exists():
            pix = QPixmap(saved_img)
            if not pix.isNull():
                self.overview_pixmap = pix
                self.lbl_img_info.setText(f"Representative image: {Path(saved_img).name}")
                self.refresh_overview_pixmap()
                return

        # Auto-detect Composite.jpg in executable folder, _internal, or script folder
        base_dirs = [Path(sys.executable).resolve().parent]
        if getattr(sys, "_MEIPASS", None):
            base_dirs.append(Path(sys._MEIPASS))
        base_dirs.append(Path(__file__).resolve().parent)

        for bdir in base_dirs:
            for cand_name in ("Composite.jpg", "Composite.png", "composite.jpg", "composite.png"):
                cand = bdir / cand_name
                if cand.exists():
                    pix = QPixmap(str(cand))
                    if not pix.isNull():
                        self.overview_pixmap = pix
                        self.lbl_img_info.setText(f"Representative image: {cand.name}")
                        self.refresh_overview_pixmap()
                        return

        self.overview_pixmap = None
        self.lbl_overview_canvas.clear()
        self.lbl_overview_canvas.setText("Click 'Load Representative Image...' above to display your figure.")

    def browse_overview_image(self):
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "Select Representative Image",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp)"
        )
        if not fp:
            return
        pix = QPixmap(fp)
        if pix.isNull():
            QMessageBox.warning(self, "Invalid Image", "Could not load the selected image file.")
            return
        self.overview_pixmap = pix
        self.config["overview_image_path"] = fp
        self.save_welcome_config()
        self.lbl_img_info.setText(f"Representative image: {Path(fp).name}")
        self.refresh_overview_pixmap()

    def clear_overview_image(self):
        self.config["overview_image_path"] = ""
        self.save_welcome_config()
        self.overview_pixmap = None
        self.lbl_overview_canvas.clear()
        self.lbl_overview_canvas.setText("Click 'Load Representative Image...' above to display your figure.")
        self.lbl_img_info.setText("No representative image loaded yet.")

    def refresh_overview_pixmap(self):
        if self.overview_pixmap is None or self.overview_pixmap.isNull():
            return
        target_size = self.lbl_overview_canvas.size()
        if target_size.width() < 50 or target_size.height() < 50:
            target_size = QSize(1100, 720)
        scaled = self.overview_pixmap.scaled(
            target_size - QSize(12, 12),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.lbl_overview_canvas.setPixmap(scaled)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_overview_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_overview_pixmap()

    def open_guide(self):
        dlg = UserGuideDialog(self)
        dlg.exec_()

    def accept_and_launch(self):
        self.save_welcome_config()
        self.accept()


# =============================================================================
# USER GUIDE & PARAMETER MANUAL DIALOG (ENGLISH, PLAIN-READABLE FORMULAS)
# =============================================================================
class UserGuideDialog(QDialog):
    """Comprehensive Step-by-Step Workflow, Tools & Parameter Reference Guide."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("DLFluoresenceQuantifier — User Guide & Parameter Manual")
        self.resize(1450, 950)

        layout = QVBoxLayout(self)

        header = QLabel("DLFluoresenceQuantifier — Complete User Manual")
        header.setStyleSheet("font-size: 16px; font-weight: bold; color: #90CAF9; padding: 6px;")
        layout.addWidget(header)

        tabs = QTabWidget()
        tabs.setStyleSheet("""
            QTabBar::tab {
                font-weight: bold;
                padding: 8px 16px;
            }
            QTextBrowser {
                background-color: #1E1E1E;
                color: #E0E0E0;
                border: 1px solid #3C3C3C;
                padding: 17px;
                font-size: 17px;
                line-height: 1.5;
            }
        """)

        # ---------------------------------------------------------------------
        # TAB 1: PART 1 - STEP-BY-STEP WORKFLOW
        # ---------------------------------------------------------------------
        tab_workflow = QTextBrowser()
        tab_workflow.setHtml("""
        <h2 style="color:#64B5F6;">Part 1: Step-by-Step Analysis Workflow</h2>
        <p>Follow this standardized pipeline to obtain reproducible, unbiased fluorescence measurements across Control and Treated groups:</p>

        <h3 style="color:#81D4FA;">Step 1 — Load Your Microscopy Images</h3>
        <ul>
            <li><b>Option 1A (Multichannel / LIF):</b> Click <i>Load Multichannel / LIF Images</i> to import Leica <code>.lif</code> containers (all series are extracted automatically) or multichannel <code>.tif/.tiff/.png/.jpg</code> stacks.</li>
            <li><b>Option 1B (Separate Channel Files):</b> If your microscope saved each fluorophore as a separate grayscale file (e.g., one file for Tubulin and one for DAPI/Brightfield), click <i>Merge Separate Files</i> and assign them to Red (R), Green (G), and Blue (B).</li>
            <li><b>Check Saturation:</b> Look at the red warning label at the bottom of the toolbar. If a channel shows saturation (pixels hitting maximum detector capacity), note that intensity comparisons on that channel may be clipped.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 2 — Inspect &amp; Navigate the Field of View</h3>
        <ul>
            <li>Use the <b>Mouse Wheel</b> over the image to zoom in/out smoothly on specific cells or neurites.</li>
            <li>Hold <b>Right-Click and Drag</b> (or Middle-Click) to pan across the zoomed image. Click <i>Reset Zoom</i> at any time to restore the full field.</li>
            <li>Toggle <b>Channel R / G / B</b> checkboxes above the image to inspect individual markers without altering raw pixel data.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 3 — Exclude Artifacts &amp; Define ROIs (Optional)</h3>
        <ul>
            <li><b>Exclude Debris (Section 3):</b> If bright dust, dead cell clumps, or folding artifacts are present, draw a Red Circle or Freehand Exclusion mask. Excluded pixels are completely removed from all threshold, background, and intensity calculations.</li>
            <li><b>Define Target ROIs (Section 2):</b> Draw Yellow Circle or Freehand ROIs if you want to measure specific regions or sub-structures. If no Yellow ROI is drawn, the software automatically quantifies the entire valid field of view.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 4 — Count or Segment Nuclei (Fluorescence &amp; Brightfield — Section 4)</h3>
        <ul>
            <li><b>Option A1 — Fluorescence AI + Watershed:</b> Set <i>Nuclei Channel</i>, draw 2–3 tight green circles inside sample nuclei, set <b>Min Nucleus Area (px)</b> and <b>Splitting Diameter (px)</b>, then click <i>Train &amp; Split All Nuclei</i>.</li>
            <li><b>Option A2 — Brightfield Template &amp; Shape AI:</b> Check <i>Brightfield Mode</i>, draw 3–5 green circles inside sample nuclei (without spilling into cytoplasm), draw orange circles on dense cytoplasm/debris, and set <b>Min Circularity %</b> to <code>40–55</code> to discard elongated cytoplasmic shadows. Save/reuse templates across sessions with <i>Save/Load AI Model (.aim)</i>.</li>
            <li><b>Option B — Manual Tracing (Ideal for Few Cells):</b> Click <b>Draw Manual Nucleus (Circle)</b> or <b>Freehand</b> and trace directly around each nucleus (shown in cyan).</li>
            <li><b>Option C — Direct Manual Number Entry:</b> Type the exact number of nuclei visible in the field into <b>Manual Nuclei Count (0 = Auto)</b>.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 5 — Calibrate Independent Channel Thresholds on a Control Image (Section 5)</h3>
        <ul>
            <li>Select a representative <b>Control image</b> from the right gallery.</li>
            <li>Set an independent threshold for <b>Threshold Ch 1 (Red)</b>, <b>Threshold Ch 2 (Green)</b>, and <b>Threshold Ch 3 (Blue)</b> (either by clicking <i>Otsu All 3 Channels</i> or adjusting each channel individually with <i>Show Selected Channel Preview (Magenta)</i> active).</li>
            <li><b>Important:</b> Keep these three channel thresholds fixed across all images in the session so Control and Treated samples are compared on the exact same scale.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 6 — Configure Double Labeling / Colocalization (Section 6)</h3>
        <ul>
            <li>Select the two channels to compare (e.g., <i>Ch 1 (Red) + Ch 2 (Green)</i>).</li>
            <li>Set <b>Threshold Channel A</b> and <b>Threshold Channel B</b> on your Control image and check <i>Show Double-Positive Preview (Cyan)</i> to verify true colocalized signal.</li>
        </ul>

        <h3 style="color:#81D4FA;">Step 7 — Save Project &amp; Export Results to Excel (Sections 0 &amp; 7)</h3>
        <ul>
            <li>Click <b>Save Project (.cfq)</b> in Section 0 to store all images, ROIs, exclusions, manual/automatic nuclear masks, AI templates, and per-channel thresholds in a single reloadable session file.</li>
            <li>Click <b>Export ALL Loaded Images to Excel (.xlsx)</b> to generate a formatted workbook containing <i>Quantification</i>, <i>Colocalization</i>, and <i>Parameter Guide</i> sheets.</li>
        </ul>

        <h3 style="color:#CE93D8;">Step 8 — Single-Nucleus Foci &amp; Morphometry Analysis (Tab 2: Nuclear Foci &amp; Morphometry)</h3>
        <ul>
            <li>Switch to the second central tab <b>2. Nuclear Foci &amp; Morphometry (DNA Damage)</b> at the top of the workspace.</li>
            <li><b>Select Nuclei Source:</b> Use the nuclei already segmented/traced in Tab 1 (<i>Use Tab 1 Nuclei Masks</i>) or run rapid built-in <i>Auto Otsu + Watershed</i> segmentation on the DAPI/Nuclei channel (with optional border exclusion).</li>
            <li><b>Configure Foci Detection (Green &amp; Red):</b> Set the <i>Foci Radius (px)</i>, <i>Green Prominence / SNR</i>, <i>Red Prominence / SNR</i>, and <i>Max Colocalization Distance (px)</i>, then click <b>Detect Foci &amp; Morphometry (Current Image)</b> or <b>Analyze ALL Loaded Images (Batch)</b>.</li>
            <li><b>Inspect &amp; Plot Distributions:</b> Click any nucleus row in the table to highlight it on the image and scatter plot, customize the <b>X-Axis</b>, <b>Y-Axis</b>, and <b>Color Points By</b> dropdowns, and export both the multi-sheet <b>Excel (.xlsx)</b> and multi-page <b>PDF Report (.pdf)</b>.</li>
        </ul>
        """)
        tabs.addTab(tab_workflow, "1. Step-by-Step Workflow")

        # ---------------------------------------------------------------------
        # TAB 2: PART 2A - HOW THE SOFTWARE & TOOLS WORK
        # ---------------------------------------------------------------------
        tab_tools = QTextBrowser()
        tab_tools.setHtml("""
        <h2 style="color:#64B5F6;">Part 2A: How the Software &amp; Tools Work Internally</h2>

        <h3 style="color:#81D4FA;">1. Raw Bit-Depth Preservation vs. Display Normalization</h3>
        <p>When you toggle R/G/B checkboxes or zoom in, the viewer applies percentile contrast stretching (1st to 99.5th percentile) purely for visual clarity on your monitor. <b>All mathematical measurements (Mean Intensity, IntDen, CTCF, Otsu, and Colocalization) are computed strictly on the untouched raw detector pixel values</b> (8-bit: 0–255, 12-bit: 0–4095, or 16-bit: 0–65535).</p>

        <h3 style="color:#81D4FA;">2. Region Hierarchy &amp; Mask Priority Rules</h3>
        <ol>
            <li><b>Artifact Exclusion Always Wins:</b> Any pixel inside a Red Exclusion mask is subtracted first from every calculation.</li>
            <li><b>Single-Nucleus Mode (if checked):</b> If <i>Quantify ONLY inside detected / traced nuclei</i> is active, each separated or manually traced nucleus (<code>Nucleus_1</code>, <code>Nucleus_2</code>, ...) is measured individually.</li>
            <li><b>ROI Mode vs. Whole Field:</b> Otherwise, if one or more Yellow ROIs exist, each ROI is measured separately. If no Yellow ROI is drawn, the entire non-excluded image is measured as <i>Whole Field</i>.</li>
        </ol>

        <h3 style="color:#81D4FA;">3. Morpho-Textural AI, Template Memory &amp; Circularity Filter (Section 4)</h3>
        <ul>
            <li><b>Chromatin Granularity &amp; Blob Geometry:</b> Each pixel is evaluated for multi-scale local variance (granularity), Difference-of-Gaussians (DoG), and Hessian matrix eigenvalues (separating globular nuclei from elongated neurites/cytoplasmic folds).</li>
            <li><b>Stored Nuclear Templates:</b> Your green sample circles are saved as normalized intensity and gradient templates and matched across the field so the AI remembers nuclear texture even in low-contrast brightfield images.</li>
            <li><b>Circularity Filter:</b> Segmented objects are filtered by roundness <code>4 * pi * Area / Perimeter^2</code> (max 100% = perfect circle) using <b>Min Circularity %</b>.</li>
        </ul>

        <h3 style="color:#81D4FA;">4. Per-Channel Session Thresholding &amp; Colocalization Engine (Sections 5 &amp; 6)</h3>
        <ul>
            <li><b>Independent Channel Cutoffs:</b> Each of the 3 channels (Red, Green, Blue) stores its own session threshold. Any channel left at <code>0</code> falls back to per-image Auto Otsu; any channel with a positive value uses that exact locked threshold across all images.</li>
            <li><b>Visual Overlays:</b> Single-channel suprathreshold pixels for the selected <i>Preview Channel</i> are highlighted in <b>Magenta</b>; double-positive colocalized pixels (exceeding both Threshold A and Threshold B simultaneously) are highlighted in <b>Cyan</b>.</li>
        </ul>

        <h3 style="color:#CE93D8;">5. Single-Nucleus DNA Damage Foci &amp; Colocalization Engine (Focinator-Style)</h3>
        <ul>
            <li><b>Local Background-Normalized Spot Detection:</b> Inside each individual nucleus, raw Green and Red channels are smoothed at the target focus radius and evaluated via local peak detection (<code>peak_local_max</code>) against a local nuclear background baseline (median + <i>SNR Multiplier</i> &times; MAD/SD). This prevents bright pan-nuclear background from creating false-positive foci.</li>
            <li><b>Nearest-Neighbor Optimal Colocalization:</b> Every detected Green focus is matched against Red foci inside the same nucleus using Euclidean KD-Tree distance (<code>&le; Max Coloc Distance px</code>) with one-to-one optimal pairing, classifying foci into <i>Green-Only</i>, <i>Red-Only</i>, and <i>Colocalized (Green + Red)</i>.</li>
            <li><b>Nuclear Morphometry &amp; Cell-Cycle Proxy:</b> Each nucleus is simultaneously measured for Area, Perimeter, Circularity Index, Aspect Ratio, Solidity, and Total Nuclear Channel Integrated Density (DAPI DNA content), enabling direct scatter correlation between cell-cycle phase / nuclear morphology and DNA damage burden.</li>
        </ul>
        """)
        tabs.addTab(tab_tools, "2. How the Tools Work")

        # ---------------------------------------------------------------------
        # TAB 3: PART 2B - CALCULATED PARAMETERS & PLAIN-READABLE FORMULAS
        # ---------------------------------------------------------------------
        tab_params = QTextBrowser()
        tab_params.setHtml("""
        <h2 style="color:#64B5F6;">Part 2B: Calculated Parameters &amp; Formulas</h2>
        <p>All formulas below use standard arithmetic notation matching the exported Excel workbook.</p>

        <h3 style="color:#81D4FA;">Sheet 1: Single-Channel Quantification Parameters</h3>
        <table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse; width:100%; border-color:#cfd8dc;">
            <tr style="background-color:#64B5F6; color:white;">
                <th align="left" width="26%">Excel Column</th>
                <th align="left" width="37%">Biological / Technical Meaning</th>
                <th align="left" width="37%">Exact Formula</th>
            </tr>
            <tr>
                <td><b>Nuclei Count</b></td>
                <td>Number of nuclei in the region (from automatic detection with Min Area &amp; Circularity filters, manual tracing, or Manual Count override).</td>
                <td>Manual Count override (if &gt; 0), else count of unique valid nuclear labels</td>
            </tr>
            <tr>
                <td><b>Total Analyzed Area (px)</b></td>
                <td>Total number of valid pixels measured after subtracting Red exclusions.</td>
                <td>Count of pixels inside target region and outside exclusion mask</td>
            </tr>
            <tr>
                <td><b>Mean Background</b></td>
                <td>Baseline non-specific background intensity of the image channel.</td>
                <td>5th percentile of pixel intensities across all non-excluded pixels</td>
            </tr>
            <tr>
                <td><b>Area % (Raw)</b></td>
                <td>Percentage of analyzed area occupied by positive fluorescence signal above that channel's threshold.</td>
                <td>(Count of pixels &gt; Channel Threshold / Total Analyzed Area) x 100</td>
            </tr>
            <tr>
                <td><b>Area % per Nucleus</b></td>
                <td>Positive thresholded area percentage normalized per cell/nucleus.</td>
                <td>Area % (Raw) / Nuclei Count</td>
            </tr>
            <tr>
                <td><b>Mean Pixel Intensity (Raw)</b></td>
                <td>Average fluorescence brightness per pixel across the analyzed region.</td>
                <td>IntDen (Raw) / Total Analyzed Area (px)</td>
            </tr>
            <tr>
                <td><b>Mean Pixel Intensity per Nucleus</b></td>
                <td>Average fluorescence intensity normalized by cell/nuclei count.</td>
                <td>Mean Pixel Intensity (Raw) / Nuclei Count</td>
            </tr>
            <tr>
                <td><b>IntDen (Raw)</b></td>
                <td>Integrated Density: total cumulative fluorescence signal in the region.</td>
                <td>Sum of all raw pixel intensities inside the analyzed region</td>
            </tr>
            <tr>
                <td><b>IntDen per Nucleus</b></td>
                <td>Total cumulative raw fluorescence signal per single nucleus.</td>
                <td>IntDen (Raw) / Nuclei Count</td>
            </tr>
            <tr>
                <td><b>CTCF (Raw)</b></td>
                <td>Corrected Total Cell Fluorescence: total signal with local background removed.</td>
                <td>IntDen (Raw) - (Total Analyzed Area (px) x Mean Background)</td>
            </tr>
            <tr>
                <td><b>CTCF per Nucleus</b></td>
                <td>Gold-standard background-corrected fluorescence per single cell/nucleus.</td>
                <td>CTCF (Raw) / Nuclei Count</td>
            </tr>
            <tr>
                <td><b>Saturation Detected</b></td>
                <td>Quality-control flag indicating clipped detector pixels (255, 4095, or 65535).</td>
                <td>YES if any valid pixel &gt;= max bit-depth value, otherwise NO</td>
            </tr>
        </table>

        <h3 style="color:#4DB6AC; margin-top:16px;">Sheet 2: Colocalization / Double-Labeling Parameters</h3>
        <table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse; width:100%; border-color:#cfd8dc;">
            <tr style="background-color:#4DB6AC; color:white;">
                <th align="left" width="26%">Excel Column</th>
                <th align="left" width="37%">Biological / Technical Meaning</th>
                <th align="left" width="37%">Exact Formula</th>
            </tr>
            <tr>
                <td><b>Ch A Positive Area %</b></td>
                <td>Percentage of analyzed area positive for the first marker (Channel A).</td>
                <td>(Count of pixels with Ch A &gt; Threshold A / Total Area) x 100</td>
            </tr>
            <tr>
                <td><b>Ch B Positive Area %</b></td>
                <td>Percentage of analyzed area positive for the second marker (Channel B).</td>
                <td>(Count of pixels with Ch B &gt; Threshold B / Total Area) x 100</td>
            </tr>
            <tr>
                <td><b>Double-Positive Area % (A &amp; B)</b></td>
                <td>Percentage of analyzed area simultaneously positive for both markers.</td>
                <td>(Count of pixels where Ch A &gt; Thresh A AND Ch B &gt; Thresh B) / Total Area x 100</td>
            </tr>
            <tr>
                <td><b>Manders M1 (Ch A in Ch B)</b></td>
                <td>Fraction of total positive Channel A fluorescence intensity that overlaps with positive Channel B signal (range: 0 to 1).</td>
                <td>Sum(Ch A intensity where Ch A &gt; Thresh A AND Ch B &gt; Thresh B) / Sum(Ch A intensity where Ch A &gt; Thresh A)</td>
            </tr>
            <tr>
                <td><b>Manders M2 (Ch B in Ch A)</b></td>
                <td>Fraction of total positive Channel B fluorescence intensity that overlaps with positive Channel A signal (range: 0 to 1).</td>
                <td>Sum(Ch B intensity where Ch A &gt; Thresh A AND Ch B &gt; Thresh B) / Sum(Ch B intensity where Ch B &gt; Thresh B)</td>
            </tr>
            <tr>
                <td><b>Pearson's r</b></td>
                <td>Linear correlation between Channel A and Channel B pixel intensities across the entire region (range: -1 to +1).</td>
                <td>Covariance(Ch A, Ch B) / (StdDev(Ch A) x StdDev(Ch B))</td>
            </tr>
            <tr>
                <td><b>Double-Positive Nuclei</b></td>
                <td>Number of detected/traced nuclei containing double-positive (Ch A &gt; Thresh A AND Ch B &gt; Thresh B) signal.</td>
                <td>Count of nuclear masks with at least one double-positive pixel</td>
            </tr>
            <tr>
                <td><b>Double-Positive Nuclei %</b></td>
                <td>Percentage of detected/traced nuclei that are double-positive for both markers.</td>
                <td>(Double-Positive Nuclei / Total Nuclei Count) x 100</td>
            </tr>
        </table>

        <h3 style="color:#CE93D8; margin-top:16px;">Tab 2: Single-Nucleus Foci &amp; Morphometry Parameters (Excel &amp; PDF Report)</h3>
        <table border="1" cellspacing="0" cellpadding="6" style="border-collapse:collapse; width:100%; border-color:#cfd8dc;">
            <tr style="background-color:#CE93D8; color:white;">
                <th align="left" width="26%">Parameter / Column</th>
                <th align="left" width="37%">Biological / Technical Meaning</th>
                <th align="left" width="37%">Exact Formula</th>
            </tr>
            <tr>
                <td><b>Area (px) &amp; Perimeter (px)</b></td>
                <td>Projected nuclear cross-sectional area and boundary length of each individual nucleus.</td>
                <td>Pixel count inside nuclear mask; contour arc length in pixels</td>
            </tr>
            <tr>
                <td><b>Circularity Index</b></td>
                <td>Nuclear roundness (1.00 = perfect circle; lower values indicate lobulated, irregular, or apoptotic nuclei).</td>
                <td>(4 x pi x Area) / (Perimeter^2)</td>
            </tr>
            <tr>
                <td><b>Aspect Ratio &amp; Solidity</b></td>
                <td>Elongation (Major / Minor axis) and contour convexity (Area / Convex Hull Area; detects nuclear blebbing).</td>
                <td>Major_Axis / Minor_Axis; Area / Convex_Area</td>
            </tr>
            <tr>
                <td><b>Nucleus IntDen &amp; Mean Intensity</b></td>
                <td>Total and mean intensity of the nuclear stain (e.g., DAPI DNA content proxy for G1 vs S vs G2/M phase).</td>
                <td>Sum(raw nuclear channel pixels); IntDen / Area</td>
            </tr>
            <tr>
                <td><b>Nuclear Health Index (%)</b></td>
                <td>Composite DAPI nuclear integrity score (0-100%) combining morphological roundness/solidity with dimensional and chromatin stability vs. baseline control median.</td>
                <td>100 x [0.4 x (Circularity + Solidity)/2 + 0.3 x exp(-|Area - Med_Area|/Med_Area) + 0.3 x exp(-|MeanInt - Med_MeanInt|/Med_MeanInt)]</td>
            </tr>
            <tr>
                <td><b>Foci Green / Foci Red</b></td>
                <td>Number of discrete DNA damage foci detected inside that specific nucleus in the Green and Red channels.</td>
                <td>Count of local maxima &gt; (Nuclear Median + SNR x Nuclear Noise) separated by Min Distance</td>
            </tr>
            <tr>
                <td><b>Colocalized Foci (Green+Red)</b></td>
                <td>Number of foci simultaneously positive in both Green and Red channels within the colocalization radius.</td>
                <td>One-to-one paired Green &amp; Red foci with Euclidean distance &lt;= Max Coloc Distance (px)</td>
            </tr>
            <tr>
                <td><b>Green-Only &amp; Red-Only Foci</b></td>
                <td>Unpaired single-positive foci in each channel inside the nucleus.</td>
                <td>Foci Green - Colocalized Foci; Foci Red - Colocalized Foci</td>
            </tr>
            <tr>
                <td><b>% Coloc (of Green / of Red)</b></td>
                <td>Percentage of Green foci colocalizing with Red (and vice versa) per nucleus.</td>
                <td>(Colocalized Foci / Foci Green) x 100; (Colocalized Foci / Foci Red) x 100</td>
            </tr>
            <tr>
                <td><b>Foci Density (per 1000 px)</b></td>
                <td>Foci count normalized to nuclear size (eliminates bias from larger polyploid/G2 nuclei).</td>
                <td>(Foci Count / Area) x 1000</td>
            </tr>
            <tr>
                <td><b>Mean Focus Peak Intensity (G / R)</b></td>
                <td>Average peak brightness of the detected foci inside the nucleus (measures protein recruitment per focus).</td>
                <td>Mean of raw peak intensities across all detected foci in that nucleus</td>
            </tr>
            <tr>
                <td><b>Positive Cell Flag (&gt;= N Foci)</b></td>
                <td>Binary classification of whether the nucleus exceeds the user-defined damage threshold (e.g., &gt;= 5 foci).</td>
                <td>YES if (Foci Green &gt;= Cutoff OR Foci Red &gt;= Cutoff), else NO</td>
            </tr>
        </table>
        """)
        tabs.addTab(tab_params, "3. Parameters & Formulas")

        layout.addWidget(tabs)

        btn_close = QPushButton("Close Guide")
        btn_close.setStyleSheet("font-weight: bold; padding: 6px 18px;")
        btn_close.clicked.connect(self.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)


# =============================================================================
# INTERACTIVE NUCLEI LEARNING, TEMPLATE MEMORY & INDIVIDUAL SEPARATION ENGINE
# =============================================================================
def extract_nucleus_templates(norm_img, nuc_example_masks):
    """
    Extracts normalized intensity + gradient patches (templates) from user-drawn
    sample nuclei so the model remembers nuclear appearance and granularity.
    """
    templates = []
    grad_img = filters.sobel(filters.gaussian(norm_img, sigma=1.0)).astype(np.float32)

    for m in nuc_example_masks:
        ys, xs = np.where(m)
        if len(ys) < 16:
            continue
        y0, y1 = max(0, ys.min() - 2), min(norm_img.shape[0], ys.max() + 3)
        x0, x1 = max(0, xs.min() - 2), min(norm_img.shape[1], xs.max() + 3)
        patch_int = norm_img[y0:y1, x0:x1].astype(np.float32)
        patch_grad = grad_img[y0:y1, x0:x1].astype(np.float32)

        if patch_int.shape[0] >= 5 and patch_int.shape[1] >= 5 and patch_int.std() > 1e-4:
            templates.append((patch_int, patch_grad))
    return templates


def compute_template_similarity_maps(norm_img, templates):
    """
    Matches stored nuclear templates (including 90-deg rotations) across the image
    to produce intensity-template and edge-template correlation feature maps.
    """
    h, w = norm_img.shape
    if not templates:
        return np.zeros((h, w), dtype=np.float32), np.zeros((h, w), dtype=np.float32)

    grad_img = filters.sobel(filters.gaussian(norm_img, sigma=1.0)).astype(np.float32)
    src_int = norm_img.astype(np.float32)

    best_int_corr = np.full((h, w), -1.0, dtype=np.float32)
    best_grad_corr = np.full((h, w), -1.0, dtype=np.float32)

    for patch_int, patch_grad in templates[:8]:
        for k_rot in (0, 1):
            p_i = np.rot90(patch_int, k_rot)
            p_g = np.rot90(patch_grad, k_rot)
            th, tw = p_i.shape
            if th >= h - 2 or tw >= w - 2 or th < 5 or tw < 5:
                continue

            res_i = cv2.matchTemplate(src_int, p_i, cv2.TM_CCOEFF_NORMED)
            pad_top = th // 2
            pad_bottom = h - res_i.shape[0] - pad_top
            pad_left = tw // 2
            pad_right = w - res_i.shape[1] - pad_left
            aligned_i = np.pad(res_i, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
            best_int_corr = np.maximum(best_int_corr, aligned_i)

            if p_g.std() > 1e-4:
                res_g = cv2.matchTemplate(grad_img, p_g, cv2.TM_CCOEFF_NORMED)
                aligned_g = np.pad(res_g, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="edge")
                best_grad_corr = np.maximum(best_grad_corr, aligned_g)

    best_int_corr = np.clip(best_int_corr, 0.0, 1.0)
    best_grad_corr = np.clip(best_grad_corr, 0.0, 1.0)
    return best_int_corr, best_grad_corr


def extract_pixel_features(img_raw, templates=None):
    """
    Extracts multi-scale intensity, gradient, chromatin granularity, Difference-of-Gaussians,
    Hessian shape eigenvalues, and stored nuclear template correlation maps per pixel.
    """
    img = img_raw.astype(np.float32)
    p1, p99 = np.percentile(img, (1, 99))
    norm = np.clip((img - p1) / (p99 - p1 + 1e-5), 0, 1).astype(np.float32)

    feats = [norm]
    blurs = {}
    for sigma in [1.0, 2.5, 5.0, 10.0]:
        blur = filters.gaussian(norm, sigma=sigma).astype(np.float32)
        edges = filters.sobel(blur).astype(np.float32)
        blurs[sigma] = blur
        feats.append(blur)
        feats.append(edges)

    # Difference of Gaussians (highlights globular/round nuclear bodies)
    feats.append(blurs[1.0] - blurs[5.0])
    feats.append(blurs[2.5] - blurs[10.0])

    # Multi-scale granularity (fine size=3 & medium size=7 local std)
    for win_size in (3, 7):
        mean_sq = ndi.uniform_filter(norm ** 2, size=win_size)
        sq_mean = ndi.uniform_filter(norm, size=win_size) ** 2
        local_std = np.sqrt(np.clip(mean_sq - sq_mean, 0, None)).astype(np.float32)
        feats.append(local_std)

    # Laplacian & Hessian eigenvalues (distinguishes round blobs from elongated fibers)
    lap = ndi.gaussian_laplace(norm, sigma=3.0).astype(np.float32)
    feats.append(lap)

    H_elems = feature.hessian_matrix(blurs[2.5], sigma=2.0, order="rc", use_gaussian_derivatives=True)
    l1, l2 = feature.hessian_matrix_eigvals(H_elems)
    feats.append(l1.astype(np.float32))
    feats.append(l2.astype(np.float32))

    # Stored nuclear template similarity maps
    tmpl_int, tmpl_grad = compute_template_similarity_maps(norm, templates)
    feats.append(tmpl_int)
    feats.append(tmpl_grad)

    return np.stack(feats, axis=-1), norm


def train_and_predict_nuclei(
    img_raw,
    nuc_example_masks,
    bg_example_masks,
    trained_clf=None,
    est_diameter=25,
    min_nucleus_area=150,
    min_circularity=0.0,
    prob_threshold=0.65,
    is_brightfield=False
):
    """
    Trains a morpho-textural Random Forest classifier + nuclear template memory on
    user-drawn example ROIs, separates touching nuclei using an intensity- and
    distance-weighted Watershed, and filters out objects below min_nucleus_area (px)
    or min_circularity.
    """
    orig_h, orig_w = img_raw.shape
    scale = 0.5 if max(orig_h, orig_w) > 800 else 1.0
    if scale < 1.0:
        img_work = cv2.resize(img_raw, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        img_work = img_raw

    img_f_full = img_raw.astype(np.float32)
    p1_f, p99_f = np.percentile(img_f_full, (1, 99))
    norm_img = np.clip((img_f_full - p1_f) / (p99_f - p1_f + 1e-5), 0, 1).astype(np.float32)

    img_f = img_work.astype(np.float32)
    p1, p99 = np.percentile(img_f, (1, 99))
    norm_preview = np.clip((img_f - p1) / (p99 - p1 + 1e-5), 0, 1).astype(np.float32)

    if len(nuc_example_masks) > 0:
        if scale < 1.0:
            wh, ww = img_work.shape
            work_nuc_masks = [
                cv2.resize(m.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST).astype(bool)
                for m in nuc_example_masks
            ]
            work_bg_masks = [
                cv2.resize(m.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST).astype(bool)
                for m in bg_example_masks
            ]
        else:
            work_nuc_masks = nuc_example_masks
            work_bg_masks = bg_example_masks

        templates = extract_nucleus_templates(norm_preview, work_nuc_masks)
        feat_stack, _ = extract_pixel_features(img_work, templates=templates)
        h, w, n_feats = feat_stack.shape

        pos_mask = np.zeros((h, w), dtype=bool)
        for m in work_nuc_masks:
            pos_mask |= m

        neg_mask = np.zeros((h, w), dtype=bool)
        for m in work_bg_masks:
            neg_mask |= m

        if not neg_mask.any():
            dilated_pos = morphology.binary_dilation(pos_mask, morphology.disk(max(4, int(12 * scale))))
            neg_mask = ~dilated_pos

        X_pos = feat_stack[pos_mask]
        X_neg = feat_stack[neg_mask]

        max_samples = 4500
        if len(X_pos) > max_samples:
            idx = np.random.choice(len(X_pos), max_samples, replace=False)
            X_pos = X_pos[idx]
        if len(X_neg) > max_samples:
            idx = np.random.choice(len(X_neg), max_samples, replace=False)
            X_neg = X_neg[idx]

        X = np.vstack([X_pos, X_neg])
        y = np.concatenate([np.ones(len(X_pos), dtype=np.uint8), np.zeros(len(X_neg), dtype=np.uint8)])

        clf = RandomForestClassifier(
            n_estimators=75,
            max_depth=14,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )
        clf.fit(X, y)
        model_bundle = {"clf": clf, "templates": templates}
    else:
        if trained_clf is None:
            raise ValueError("Please draw at least 2-3 ROIs inside sample nuclei first (or load a saved .aim model)!")
        if isinstance(trained_clf, dict):
            clf = trained_clf["clf"]
            templates = trained_clf.get("templates", [])
        else:
            clf = trained_clf
            templates = []

        feat_stack, _ = extract_pixel_features(img_work, templates=templates)
        h, w, n_feats = feat_stack.shape
        model_bundle = {"clf": clf, "templates": templates}

    flat_feats = feat_stack.reshape(-1, n_feats)
    probs = clf.predict_proba(flat_feats)[:, 1].reshape(h, w)
    if scale < 1.0:
        probs = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    h, w = orig_h, orig_w

    binary = probs > prob_threshold

    binary = ndi.binary_fill_holes(binary)
    binary = morphology.remove_small_objects(binary, min_size=max(10, int(min_nucleus_area)))

    if not binary.any():
        return np.zeros((h, w), dtype=np.int32), model_bundle

    signal_map = (1.0 - norm_img) if is_brightfield else norm_img
    signal_smooth = filters.gaussian(signal_map, sigma=max(1.0, est_diameter / 10.0))

    dist_map = ndi.distance_transform_edt(binary)
    dist_norm = dist_map / (dist_map.max() + 1e-5)

    combined_height = (0.65 * signal_smooth + 0.35 * dist_norm) * binary

    min_dist = max(4, int(est_diameter * 0.55))
    coords = feature.peak_local_max(combined_height, min_distance=min_dist, labels=binary)

    mask_peaks = np.zeros((h, w), dtype=bool)
    if len(coords) > 0:
        mask_peaks[tuple(coords.T)] = True
    markers, _ = ndi.label(mask_peaks)

    raw_labels = segmentation.watershed(-combined_height, markers, mask=binary)

    clean_labels = np.zeros_like(raw_labels, dtype=np.int32)
    next_id = 1
    for prop in measure.regionprops(raw_labels):
        if prop.area < min_nucleus_area:
            continue
        if min_circularity > 0.0:
            perim = prop.perimeter if prop.perimeter > 0 else 1.0
            circularity = (4.0 * np.pi * prop.area) / (perim ** 2)
            if circularity < min_circularity:
                continue
        clean_labels[raw_labels == prop.label] = next_id
        next_id += 1

    return clean_labels, model_bundle


def safe_read_image(filepath):
    """Legge in sicurezza TIFF scientifici (multi-pagina, compressi, 4D/5D, RGBA) e immagini standard."""
    ext = Path(filepath).suffix.lower()
    img = None
    if ext in (".tif", ".tiff"):
        if tifffile is not None:
            try:
                img = tifffile.imread(str(filepath))
            except Exception:
                img = None
        if img is None:
            try:
                img = io.imread(str(filepath))
            except Exception:
                img = None
        if img is None and PILImage is not None:
            try:
                with PILImage.open(str(filepath)) as pim:
                    img = np.array(pim)
            except Exception:
                img = None
        if img is None:
            data = np.fromfile(str(filepath), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3:
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    else:
        try:
            img = io.imread(str(filepath))
        except Exception:
            if PILImage is not None:
                with PILImage.open(str(filepath)) as pim:
                    img = np.array(pim)
            else:
                data = np.fromfile(str(filepath), dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
                if img is not None and img.ndim == 3:
                    if img.shape[2] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    elif img.shape[2] == 4:
                        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

    if img is None:
        raise ValueError(f"Impossibile leggere il file immagine: {filepath}")

    # Rimuove eventuali dimensioni unitarie (es. (1, 1, 1024, 1024) -> (1024, 1024))
    img = np.squeeze(img)

    # Se è ancora >3D (es. Z-stack o time-lapse), prende il primo frame/piano Z
    while img.ndim > 3:
        img = img[0]

    # Se è un'immagine RGBA (4 canali), scarta il canale Alpha
    if img.ndim == 3:
        c_axis = int(np.argmin(img.shape))
        if img.shape[c_axis] == 4:
            if c_axis == 2:
                img = img[:, :, :3]
            elif c_axis == 0:
                img = img[:3, :, :]

    return np.ascontiguousarray(img)


def extract_single_channel(filepath):
    """Extracts a single 2D plane from an image file."""
    img = safe_read_image(filepath)
    if img.ndim == 2:
        return img
    elif img.ndim == 3:
        c_axis = np.argmin(img.shape)
        planes = [np.take(img, c, axis=c_axis) for c in range(img.shape[c_axis])]
        return max(planes, key=lambda p: np.var(p))
    return img


class MergeChannelsDialog(QDialog):
    """Dialog to combine separate single-channel files into R, G, B channels."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Merge Separate Channel Files into R, G, B")
        self.resize(620, 290)

        self.paths = {"R": "", "G": "", "B": ""}

        layout = QVBoxLayout(self)
        info = QLabel(
            "Select the image files corresponding to the same field of view.\n"
            "You can load just 2 files (e.g., Tubulin in R or G and DAPI/Brightfield in B) and leave the third empty."
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        row_name = QHBoxLayout()
        row_name.addWidget(QLabel("Field / Sample Name:"))
        self.edit_name = QLineEdit()
        self.edit_name.setPlaceholderText("e.g. CTR_Field1 (leave blank for automatic name)")
        row_name.addWidget(self.edit_name)
        layout.addLayout(row_name)

        self.edits = {}
        labels = [
            ("R", "Channel R (Red - e.g. Tubulin):", "#d32f2f"),
            ("G", "Channel G (Green - e.g. Marker 2):", "#388e3c"),
            ("B", "Channel B (Blue / Brightfield - e.g. DAPI):", "#1976d2"),
        ]

        for key, text, color in labels:
            row = QHBoxLayout()
            lbl = QLabel(text)
            lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
            lbl.setFixedWidth(285)
            edit = QLineEdit()
            edit.setReadOnly(True)
            edit.setPlaceholderText("No file selected...")
            btn = QPushButton("Browse...")
            btn.clicked.connect(lambda _, k=key: self.browse_file(k))
            row.addWidget(lbl)
            row.addWidget(edit)
            row.addWidget(btn)
            layout.addLayout(row)
            self.edits[key] = edit

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.validate_and_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def browse_file(self, key):
        fp, _ = QFileDialog.getOpenFileName(
            self, f"Select Image for Channel {key}", "", "Images (*.tif *.tiff *.jpg *.jpeg *.png)"
        )
        if fp:
            self.paths[key] = fp
            self.edits[key].setText(Path(fp).name)
            if not self.edit_name.text():
                self.edit_name.setText(Path(fp).stem)

    def validate_and_accept(self):
        if not any(self.paths.values()):
            QMessageBox.warning(self, "Warning", "Please select at least one image file!")
            return
        self.accept()


class LifChannelColorDialog(QDialog):
    """Popup per assegnare il colore (R, G, B) o Campo chiaro ai canali di un file .lif."""
    OPZIONI = [
        "Rosso (R)",
        "Verde (G)",
        "Blu (B) / DAPI",
        "Campo chiaro (Grigi)",
        "Ignora",
    ]

    def __init__(self, filename, num_channels, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Assegna Colori Canali — {filename}")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        info = QLabel(
            f"Il file .lif contiene {num_channels} canali.\n"
            "Assegna il colore corretto (o Campo chiaro) a ciascun canale:"
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        defaults = [
            "Rosso (R)",
            "Verde (G)",
            "Blu (B) / DAPI",
            "Campo chiaro (Grigi)",
        ]

        self.combos = []
        for i in range(num_channels):
            row = QHBoxLayout()
            lbl = QLabel(f"Canale {i + 1}:")
            lbl.setStyleSheet("font-weight: bold;")
            lbl.setFixedWidth(90)
            cb = QComboBox()
            cb.addItems(self.OPZIONI)
            cb.setCurrentText(defaults[i] if i < len(defaults) else "Ignora")
            row.addWidget(lbl)
            row.addWidget(cb, stretch=1)
            layout.addLayout(row)
            self.combos.append(cb)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_assignments(self):
        return [cb.currentText() for cb in self.combos]


# =============================================================================
# SINGLE-NUCLEUS FOCI & MORPHOMETRY ENGINE (FOCINATOR-STYLE) + PDF/EXCEL REPORT
# =============================================================================
FOCI_PLOT_PARAMS = [
    ("Area (px)", "Area (px)"),
    ("Perimeter (px)", "Perimeter (px)"),
    ("Circularity Index", "Circularity Index"),
    ("Aspect Ratio", "Aspect Ratio"),
    ("Solidity", "Solidity"),
    ("Nucleus Mean Intensity", "Nucleus Mean Intensity"),
    ("Nucleus IntDen (DNA Content)", "Nucleus IntDen"),
    ("Foci Green Count", "Foci Green"),
    ("Foci Red Count", "Foci Red"),
    ("Colocalized Foci (G+R)", "Colocalized Foci"),
    ("Green-Only Foci", "Green-Only Foci"),
    ("Red-Only Foci", "Red-Only Foci"),
    ("% Coloc of Green Foci", "% Coloc (of Green)"),
    ("% Coloc of Red Foci", "% Coloc (of Red)"),
    ("Green Foci Density (/1000 px)", "Green Foci Density (/1000 px)"),
    ("Red Foci Density (/1000 px)", "Red Foci Density (/1000 px)"),
    ("Coloc Foci Density (/1000 px)", "Coloc Foci Density (/1000 px)"),
    ("Green Mean Intensity", "Green Mean Intensity"),
    ("Green Positive Area (%)", "Green Positive Area (%)"),
    ("Mean Green Focus Intensity", "Mean Green Focus Intensity"),
    ("Mean Red Focus Intensity", "Mean Red Focus Intensity"),
    ("Mean Green Focus Area (px)", "Mean Green Focus Area (px)"),
    ("Total Green Foci Area (px)", "Total Green Foci Area (px)"),
    ("Mean Red Focus Area (px)", "Mean Red Focus Area (px)"),
    ("Total Red Foci Area (px)", "Total Red Foci Area (px)"),
    ("Nuclear Health Index (%)", "Nuclear Health Index (%)"),
]


def segment_nuclei_fast_otsu(img_nuc, min_area=150, min_circ=0.0, est_diam=25, exclude_borders=True, excl_mask=None):
    """Fast automatic Otsu + Distance-Watershed nuclei segmentation when Tab 1 masks are not already present."""
    img_f = img_nuc.astype(np.float32)
    h, w = img_f.shape
    if img_f.max() == 0:
        return np.zeros((h, w), dtype=np.int32)

    smooth = filters.gaussian(img_f, sigma=1.5)
    valid = smooth[~excl_mask] if (excl_mask is not None and excl_mask.any()) else smooth.ravel()
    if valid.size == 0 or valid.max() == valid.min():
        return np.zeros((h, w), dtype=np.int32)

    th = filters.threshold_otsu(valid)
    binary = smooth > th
    if excl_mask is not None and excl_mask.any():
        binary = binary & (~excl_mask)

    binary = ndi.binary_fill_holes(binary)
    binary = morphology.remove_small_objects(binary, min_size=max(10, int(min_area)))
    if exclude_borders:
        binary = segmentation.clear_border(binary)

    if not binary.any():
        return np.zeros((h, w), dtype=np.int32)

    dist = ndi.distance_transform_edt(binary)
    min_dist = max(4, int(est_diam * 0.55))
    coords = feature.peak_local_max(dist, min_distance=min_dist, labels=binary)
    peaks = np.zeros((h, w), dtype=bool)
    if len(coords) > 0:
        peaks[tuple(coords.T)] = True
    markers, _ = ndi.label(peaks)
    raw_labels = segmentation.watershed(-dist, markers, mask=binary)

    clean = np.zeros((h, w), dtype=np.int32)
    nid = 1
    for prop in measure.regionprops(raw_labels):
        if prop.area < min_area:
            continue
        if min_circ > 0.0:
            perim = prop.perimeter if prop.perimeter > 0 else 1.0
            circ = (4.0 * np.pi * prop.area) / (perim ** 2)
            if circ < min_circ:
                continue
        clean[raw_labels == prop.label] = nid
        nid += 1
    return clean


def detect_channel_foci_in_nucleus(
    ch_raw, ch_smooth, nuc_mask,
    focus_radius=2, snr_thresh=3.0, abs_min_thresh=0,
    min_focus_area=1, max_focus_area=0
):
    """
    Detects discrete DNA damage foci inside a single nucleus mask using local background
    median + robust MAD noise estimation, local maxima peak detection, and watershed-based
    focus area measurement (in pixels).
    Returns an Nx4 array of (y, x, raw_peak_intensity, focus_area_px).
    """
    vals_sm = ch_smooth[nuc_mask]
    if vals_sm.size == 0 or vals_sm.max() == 0:
        return np.empty((0, 4), dtype=np.float64)

    med = float(np.median(vals_sm))
    mad = float(np.median(np.abs(vals_sm - med))) * 1.4826
    if mad < 1e-5:
        mad = float(np.std(vals_sm)) * 0.5 + 1e-5

    dyn_thresh = med + snr_thresh * mad
    eff_thresh = max(dyn_thresh, float(abs_min_thresh))

    min_dist = max(2, int(round(focus_radius * 1.6)))
    coords = feature.peak_local_max(
        ch_smooth,
        min_distance=min_dist,
        threshold_abs=eff_thresh,
        labels=nuc_mask.astype(np.uint8)
    )
    if len(coords) == 0:
        return np.empty((0, 4), dtype=np.float64)

    # Crop to nucleus bounding box for fast watershed area segmentation of each focus
    ys_n, xs_n = np.where(nuc_mask)
    y0, y1 = max(0, int(ys_n.min()) - 2), min(ch_smooth.shape[0], int(ys_n.max()) + 3)
    x0, x1 = max(0, int(xs_n.min()) - 2), min(ch_smooth.shape[1], int(xs_n.max()) + 3)

    sub_sm = ch_smooth[y0:y1, x0:x1]
    sub_nuc = nuc_mask[y0:y1, x0:x1]

    # Segment focus footprint at half-prominence above local background (or eff_thresh)
    seg_cut = max(med + 0.5 * (eff_thresh - med), float(abs_min_thresh) * 0.85)
    foci_support = (sub_sm >= seg_cut) & sub_nuc

    markers = np.zeros(sub_sm.shape, dtype=np.int32)
    for idx_p, (py, px) in enumerate(coords, start=1):
        ry, rx = int(py) - y0, int(px) - x0
        if 0 <= ry < markers.shape[0] and 0 <= rx < markers.shape[1]:
            markers[ry, rx] = idx_p
            foci_support[ry, rx] = True

    ws_foci = segmentation.watershed(-sub_sm, markers, mask=foci_support)

    peaks = []
    for idx_p, (y, x) in enumerate(coords, start=1):
        f_area = int(np.sum(ws_foci == idx_p))
        if f_area < max(1, int(min_focus_area)):
            continue
        if max_focus_area > 0 and f_area > int(max_focus_area):
            continue
        peaks.append((float(y), float(x), float(ch_raw[y, x]), float(f_area)))

    if not peaks:
        return np.empty((0, 4), dtype=np.float64)
    return np.array(peaks, dtype=np.float64)


def pair_colocalized_foci(green_pts, red_pts, max_dist=3.0):
    """
    One-to-one optimal nearest-neighbor pairing of Green and Red foci inside a nucleus
    within max_dist pixels. Returns (coloc_pairs, green_only_pts, red_only_pts).
    coloc_pairs is list of (gy, gx, ry, rx, dist).
    """
    n_g = len(green_pts)
    n_r = len(red_pts)
    if n_g == 0 or n_r == 0:
        return [], green_pts, red_pts

    tree_r = cKDTree(red_pts[:, :2])
    dists, r_idxs = tree_r.query(green_pts[:, :2], distance_upper_bound=max_dist)

    candidate_pairs = []
    for g_i in range(n_g):
        if np.isfinite(dists[g_i]) and r_idxs[g_i] < n_r:
            candidate_pairs.append((dists[g_i], g_i, int(r_idxs[g_i])))

    candidate_pairs.sort(key=lambda t: t[0])
    used_g = set()
    used_r = set()
    coloc = []
    for d, g_i, r_i in candidate_pairs:
        if g_i not in used_g and r_i not in used_r:
            used_g.add(g_i)
            used_r.add(r_i)
            coloc.append((
                green_pts[g_i, 0], green_pts[g_i, 1],
                red_pts[r_i, 0], red_pts[r_i, 1],
                float(d)
            ))

    g_only = np.array([green_pts[i] for i in range(n_g) if i not in used_g], dtype=np.float64)
    if len(g_only) == 0:
        g_only = np.empty((0, 4), dtype=np.float64)
    r_only = np.array([red_pts[i] for i in range(n_r) if i not in used_r], dtype=np.float64)
    if len(r_only) == 0:
        r_only = np.empty((0, 4), dtype=np.float64)

    return coloc, g_only, r_only


PHENOTYPE_OPTIONS = [
    "Negative",
    "Foci-positive",
    "Pan-nuclear / Diffuse",
    "Mixed (Diffuse + Foci)",
    "Low / Borderline",
]

PHENOTYPE_COLORS = {
    "Negative": "#78909c",               # Slate Gray
    "Foci-positive": "#00e676",          # Bright Green
    "Pan-nuclear / Diffuse": "#ff00ff",  # Magenta
    "Mixed (Diffuse + Foci)": "#ffab00", # Amber / Gold
    "Low / Borderline": "#29b6f6",       # Light Blue
}


def classify_nucleus_phenotype(green_pixels, foci_count, bg_mean, bg_std, pan_area_pct=50.0, snr_mult=3.0):
    """
    Classifies an individual nucleus into Negative, Foci-positive, Pan-nuclear / Diffuse,
    Mixed (Diffuse + Foci), or Low / Borderline based on its Green channel intensity profile
    and detected foci count.
    """
    if green_pixels.size == 0:
        return "Negative", 0.0, 0.0
    signal_thresh = bg_mean + snr_mult * bg_std
    pos_fraction = float(np.mean(green_pixels > signal_thresh) * 100.0)
    mean_intensity = float(np.mean(green_pixels))

    if pos_fraction < 5.0 and foci_count == 0:
        return "Negative", mean_intensity, pos_fraction
    if pos_fraction >= pan_area_pct and mean_intensity > (bg_mean + (snr_mult + 1.5) * bg_std):
        if foci_count > 0:
            return "Mixed (Diffuse + Foci)", mean_intensity, pos_fraction
        return "Pan-nuclear / Diffuse", mean_intensity, pos_fraction
    if foci_count > 0 and pos_fraction < pan_area_pct:
        return "Foci-positive", mean_intensity, pos_fraction
    if foci_count > 0 and pos_fraction >= pan_area_pct:
        return "Mixed (Diffuse + Foci)", mean_intensity, pos_fraction
    return "Low / Borderline", mean_intensity, pos_fraction


def analyze_single_image_foci(
    rec,
    nuc_ch_idx=2,
    green_ch_idx=1,
    red_ch_idx=0,
    use_existing_masks=True,
    exclude_border_nuclei=True,
    min_nuc_area=150,
    min_nuc_circ=0.0,
    sep_diam=25,
    focus_radius=2,
    green_snr=3.0,
    red_snr=3.0,
    green_min_int=0,
    red_min_int=0,
    min_focus_area=1,
    max_focus_area=0,
    coloc_max_dist=3.0,
    pos_foci_cutoff=5,
    pan_area_pct=50.0,
    pheno_snr_mult=3.0
):
    """
    Runs complete single-nucleus morphometry and Green/Red DNA damage foci detection + colocalization
    on an ImageRecord. Returns (nuclei_labels, per_nucleus_rows, overlay_points_dict).
    """
    h, w = rec.shape
    n_ch = len(rec.channels)
    nuc_img = rec.channels[min(nuc_ch_idx, n_ch - 1)]
    green_img = rec.channels[min(green_ch_idx, n_ch - 1)] if n_ch > 1 else np.zeros((h, w), dtype=nuc_img.dtype)
    red_img = rec.channels[min(red_ch_idx, n_ch - 1)] if n_ch > 0 else np.zeros((h, w), dtype=nuc_img.dtype)

    if use_existing_masks and rec.nuclei_mask is not None and rec.nuclei_mask.max() > 0:
        labels = rec.nuclei_mask.copy()
        if rec.excl_mask.any():
            labels[rec.excl_mask] = 0
        if exclude_border_nuclei:
            labels = segmentation.clear_border(labels)
    else:
        labels = segment_nuclei_fast_otsu(
            nuc_img,
            min_area=min_nuc_area,
            min_circ=min_nuc_circ,
            est_diam=sep_diam,
            exclude_borders=exclude_border_nuclei,
            excl_mask=rec.excl_mask
        )

    sigma_f = max(0.8, focus_radius * 0.65)
    green_smooth = filters.gaussian(green_img.astype(np.float32), sigma=sigma_f)
    red_smooth = filters.gaussian(red_img.astype(np.float32), sigma=sigma_f)

    # Estimate image-level Green background (pixels outside nuclei and outside exclusion mask)
    bg_mask = (labels == 0)
    if rec.excl_mask is not None and rec.excl_mask.any():
        bg_mask = bg_mask & (~rec.excl_mask)
    bg_vals = green_img[bg_mask].astype(np.float64) if bg_mask.any() else green_img.ravel().astype(np.float64)
    if bg_vals.size > 0:
        # Robust background using lower 80% of non-nuclear pixels to avoid debris skew
        p80 = np.percentile(bg_vals, 80)
        bg_core = bg_vals[bg_vals <= p80] if np.any(bg_vals <= p80) else bg_vals
        g_bg_mean = float(np.median(bg_core))
        g_bg_std = float(np.median(np.abs(bg_core - g_bg_mean))) * 1.4826
        if g_bg_std < 1e-5:
            g_bg_std = float(np.std(bg_core)) + 1e-5
    else:
        g_bg_mean, g_bg_std = 0.0, 1.0

    rows = []
    overlay = {
        "green_only": [],
        "red_only": [],
        "coloc": [],
        "centroids": {},
        "phenotypes": {}
    }

    for prop in measure.regionprops(labels, intensity_image=nuc_img):
        nid = int(prop.label)
        area = float(prop.area)
        if area < 10:
            continue
        perim = float(prop.perimeter) if prop.perimeter > 0 else 1.0
        circ = float(np.clip((4.0 * np.pi * area) / (perim ** 2), 0.0, 1.0))
        minor_ax = float(prop.minor_axis_length) if prop.minor_axis_length > 0 else 1.0
        aspect_ratio = float(prop.major_axis_length) / minor_ax
        solidity = float(prop.solidity)

        nuc_mean = float(prop.mean_intensity)
        nuc_intden = float(nuc_mean * area)

        sl = prop.slice
        y_off, x_off = sl[0].start, sl[1].start
        n_mask_sub = (labels[sl] == nid)
        g_pts = detect_channel_foci_in_nucleus(
            green_img[sl], green_smooth[sl], n_mask_sub,
            focus_radius=focus_radius, snr_thresh=green_snr, abs_min_thresh=green_min_int,
            min_focus_area=min_focus_area, max_focus_area=max_focus_area
        )
        if len(g_pts) > 0:
            g_pts[:, 0] += y_off
            g_pts[:, 1] += x_off

        r_pts = detect_channel_foci_in_nucleus(
            red_img[sl], red_smooth[sl], n_mask_sub,
            focus_radius=focus_radius, snr_thresh=red_snr, abs_min_thresh=red_min_int,
            min_focus_area=min_focus_area, max_focus_area=max_focus_area
        )
        if len(r_pts) > 0:
            r_pts[:, 0] += y_off
            r_pts[:, 1] += x_off

        coloc_pairs, g_only, r_only = pair_colocalized_foci(g_pts, r_pts, max_dist=coloc_max_dist)

        n_g = len(g_pts)
        n_r = len(r_pts)
        n_coloc = len(coloc_pairs)
        n_g_only = len(g_only)
        n_r_only = len(r_only)

        perc_coloc_g = (n_coloc / n_g * 100.0) if n_g > 0 else 0.0
        perc_coloc_r = (n_coloc / n_r * 100.0) if n_r > 0 else 0.0

        g_dens = (n_g / area) * 1000.0
        r_dens = (n_r / area) * 1000.0
        c_dens = (n_coloc / area) * 1000.0

        mean_g_int = float(np.mean(g_pts[:, 2])) if n_g > 0 else 0.0
        mean_r_int = float(np.mean(r_pts[:, 2])) if n_r > 0 else 0.0

        mean_g_area = float(np.mean(g_pts[:, 3])) if n_g > 0 else 0.0
        tot_g_area = float(np.sum(g_pts[:, 3])) if n_g > 0 else 0.0
        mean_r_area = float(np.mean(r_pts[:, 3])) if n_r > 0 else 0.0
        tot_r_area = float(np.sum(r_pts[:, 3])) if n_r > 0 else 0.0

        is_pos = "YES" if (n_g >= pos_foci_cutoff or n_r >= pos_foci_cutoff) else "NO"

        green_nuc_pixels = green_img[sl][n_mask_sub].astype(np.float64)
        cell_pheno, g_nuc_mean, g_pos_pct = classify_nucleus_phenotype(
            green_nuc_pixels, n_g, g_bg_mean, g_bg_std,
            pan_area_pct=pan_area_pct, snr_mult=pheno_snr_mult
        )

        cy, cx = prop.centroid
        overlay["centroids"][nid] = (float(cx), float(cy))
        overlay["phenotypes"][nid] = cell_pheno
        for pt in g_only:
            overlay["green_only"].append((float(pt[1]), float(pt[0]), nid))
        for pt in r_only:
            overlay["red_only"].append((float(pt[1]), float(pt[0]), nid))
        for cp in coloc_pairs:
            mx = 0.5 * (cp[1] + cp[3])
            my = 0.5 * (cp[0] + cp[2])
            overlay["coloc"].append((float(mx), float(my), nid))

        rows.append({
            "Image": rec.name,
            "Nucleus ID": nid,
            "Cell Phenotype": cell_pheno,
            "Green Mean Intensity": round(g_nuc_mean, 2),
            "Green Positive Area (%)": round(g_pos_pct, 2),
            "Area (px)": round(area, 1),
            "Perimeter (px)": round(perim, 2),
            "Circularity Index": round(circ, 4),
            "Aspect Ratio": round(aspect_ratio, 3),
            "Solidity": round(solidity, 4),
            "Nucleus Mean Intensity": round(nuc_mean, 2),
            "Nucleus IntDen": round(nuc_intden, 1),
            "Nuclear Health Index (%)": 100.0,
            "Foci Green": n_g,
            "Foci Red": n_r,
            "Colocalized Foci": n_coloc,
            "Green-Only Foci": n_g_only,
            "Red-Only Foci": n_r_only,
            "% Coloc (of Green)": round(perc_coloc_g, 2),
            "% Coloc (of Red)": round(perc_coloc_r, 2),
            "Green Foci Density (/1000 px)": round(g_dens, 3),
            "Red Foci Density (/1000 px)": round(r_dens, 3),
            "Coloc Foci Density (/1000 px)": round(c_dens, 3),
            "Mean Green Focus Intensity": round(mean_g_int, 2),
            "Mean Red Focus Intensity": round(mean_r_int, 2),
            "Mean Green Focus Area (px)": round(mean_g_area, 2),
            "Total Green Foci Area (px)": round(tot_g_area, 1),
            "Mean Red Focus Area (px)": round(mean_r_area, 2),
            "Total Red Foci Area (px)": round(tot_r_area, 1),
            f"Positive Cell (>={pos_foci_cutoff} Foci)": is_pos,
        })

    if rows:
        med_area = float(np.median([r["Area (px)"] for r in rows])) or 1.0
        med_mean_int = float(np.median([r["Nucleus Mean Intensity"] for r in rows])) or 1.0
        for r in rows:
            s_shape = 0.5 * (r["Circularity Index"] + r["Solidity"])
            s_size = float(np.exp(-abs(r["Area (px)"] - med_area) / med_area))
            s_chrom = float(np.exp(-abs(r["Nucleus Mean Intensity"] - med_mean_int) / med_mean_int))
            nhs = 100.0 * (0.4 * s_shape + 0.3 * s_size + 0.3 * s_chrom)
            r["Nuclear Health Index (%)"] = round(float(np.clip(nhs, 0.0, 100.0)), 2)

    return labels, rows, overlay


class PdfChartSelectionDialog(QDialog):
    """Dialog allowing the user to select which sections/charts to include in the PDF report,
    plus add custom Scatter Plots or Frequency Histograms."""
    def __init__(self, parent_tab, current_x_label, current_y_label, current_c_label, is_curr_hist):
        super().__init__(parent_tab)
        self.parent_tab = parent_tab
        self.setWindowTitle("Select Charts & Sections for PDF Report")
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        lbl_intro = QLabel("Choose which visual panels, summary tables, and charts to include in the exported PDF:")
        lbl_intro.setStyleSheet("font-weight: bold; color: #90CAF9;")
        lbl_intro.setWordWrap(True)
        layout.addWidget(lbl_intro)

        # 1. Standard Page 1 Components
        grp_p1 = QGroupBox("1. Overview Image, Active Chart & Summary Table")
        p1_lay = QVBoxLayout()
        self.chk_img_overlay = QCheckBox("Segmented Nuclei & Foci Overlay Image (Active Field)")
        self.chk_img_overlay.setChecked(True)

        curr_desc = f"Frequency Histogram ({current_x_label})" if is_curr_hist else f"Scatter Plot ({current_y_label} vs. {current_x_label})"
        self.chk_active_plot = QCheckBox(f"Current Interactive Plot: {curr_desc}")
        self.chk_active_plot.setChecked(True)

        self.chk_summary_table = QCheckBox("Summary Statistics Table (per Image)")
        self.chk_summary_table.setChecked(True)

        p1_lay.addWidget(self.chk_img_overlay)
        p1_lay.addWidget(self.chk_active_plot)
        p1_lay.addWidget(self.chk_summary_table)
        grp_p1.setLayout(p1_lay)
        layout.addWidget(grp_p1)

        # 2. Multiparametric Charts (Preset + Custom)
        grp_charts = QGroupBox("2. Multiparametric Charts (4 per Page)")
        c_lay = QVBoxLayout()
        c_lay.setSpacing(6)

        self.chart_list = QListWidget()
        self.chart_list.setSelectionMode(QAbstractItemView.SingleSelection)

        presets = [
            ("Scatter", "Area (px)", "Colocalized Foci", "Circularity Index", "Coloc Foci vs. Nuclear Area"),
            ("Scatter", "Circularity Index", "Foci Green", "Foci Red", "Green Foci vs. Circularity Index"),
            ("Scatter", "Nucleus IntDen", "Foci Green", "Colocalized Foci", "Green Foci vs. DAPI DNA Content (IntDen)"),
            ("Scatter", "Foci Green", "Foci Red", "Circularity Index", "Red Foci vs. Green Foci per Nucleus"),
            ("Histogram", "Foci Green", "", "", "Distribution of Green Foci per Nucleus"),
            ("Histogram", "Foci Red", "", "", "Distribution of Red Foci per Nucleus"),
            ("Histogram", "Colocalized Foci", "", "", "Distribution of Colocalized Foci per Nucleus"),
            ("Histogram", "Nuclear Health Index (%)", "", "", "Distribution of Nuclear Health Index (%)"),
        ]
        for idx_p, spec in enumerate(presets):
            self._add_chart_item(spec, checked=(idx_p < 4))

        c_lay.addWidget(self.chart_list, stretch=1)

        # Quick Select All / None
        row_sel = QHBoxLayout()
        btn_all = QPushButton("Select All Charts")
        btn_all.clicked.connect(lambda: self._set_all_checked(True))
        btn_none = QPushButton("Deselect All Charts")
        btn_none.clicked.connect(lambda: self._set_all_checked(False))
        row_sel.addWidget(btn_all)
        row_sel.addWidget(btn_none)
        row_sel.addStretch()
        c_lay.addLayout(row_sel)

        # Add Custom Chart Builder
        grp_add = QGroupBox("Add Custom Chart to PDF")
        add_lay = QVBoxLayout()
        add_lay.setSpacing(5)

        r_type = QHBoxLayout()
        r_type.addWidget(QLabel("Type:"))
        self.combo_type = QComboBox()
        self.combo_type.addItems(["Scatter", "Histogram"])
        self.combo_type.currentIndexChanged.connect(self._on_custom_type_changed)
        r_type.addWidget(self.combo_type)

        r_type.addWidget(QLabel("X:"))
        self.combo_x = QComboBox()
        for lbl, key in FOCI_PLOT_PARAMS:
            self.combo_x.addItem(lbl, key)
        r_type.addWidget(self.combo_x, stretch=1)
        add_lay.addLayout(r_type)

        r_yz = QHBoxLayout()
        self.lbl_y = QLabel("Y:")
        r_yz.addWidget(self.lbl_y)
        self.combo_y = QComboBox()
        for lbl, key in FOCI_PLOT_PARAMS:
            self.combo_y.addItem(lbl, key)
        self.combo_y.setCurrentIndex(7)
        r_yz.addWidget(self.combo_y, stretch=1)

        self.lbl_c = QLabel("Color:")
        r_yz.addWidget(self.lbl_c)
        self.combo_c = QComboBox()
        self.combo_c.addItem("None (Uniform Blue)", "")
        self.combo_c.addItem("Image / Condition (Categorical)", "__IMAGE_GROUP__")
        for lbl, key in FOCI_PLOT_PARAMS:
            self.combo_c.addItem(lbl, key)
        self.combo_c.setCurrentIndex(4)
        r_yz.addWidget(self.combo_c, stretch=1)

        btn_add = QPushButton("+ Add Chart")
        btn_add.setStyleSheet("background-color: #1565c0; color: white; font-weight: bold;")
        btn_add.clicked.connect(self._add_custom_chart)
        r_yz.addWidget(btn_add)
        add_lay.addLayout(r_yz)

        grp_add.setLayout(add_lay)
        c_lay.addWidget(grp_add)

        grp_charts.setLayout(c_lay)
        layout.addWidget(grp_charts, stretch=1)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Export PDF")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_custom_type_changed(self, idx):
        is_hist = (idx == 1)
        self.lbl_y.setVisible(not is_hist)
        self.combo_y.setVisible(not is_hist)
        self.lbl_c.setVisible(not is_hist)
        self.combo_c.setVisible(not is_hist)

    def _add_chart_item(self, spec, checked=True):
        ctype, xk, yk, ck, title = spec
        prefix = "[Histogram]" if ctype == "Histogram" else "[Scatter]"
        item = QListWidgetItem(f"{prefix} {title}")
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        item.setData(Qt.UserRole, spec)
        self.chart_list.addItem(item)

    def _add_custom_chart(self):
        ctype = self.combo_type.currentText()
        xk = self.combo_x.currentData()
        xl = self.combo_x.currentText()
        if ctype == "Histogram":
            title = f"Distribution of {xl}"
            spec = ("Histogram", xk, "", "", title)
        else:
            yk = self.combo_y.currentData()
            yl = self.combo_y.currentText()
            ck = self.combo_c.currentData()
            title = f"{yl} vs. {xl}"
            spec = ("Scatter", xk, yk, ck, title)
        self._add_chart_item(spec, checked=True)
        self.chart_list.scrollToBottom()

    def _set_all_checked(self, state):
        for i in range(self.chart_list.count()):
            self.chart_list.item(i).setCheckState(Qt.Checked if state else Qt.Unchecked)

    def get_selected_options(self):
        selected_charts = []
        for i in range(self.chart_list.count()):
            it = self.chart_list.item(i)
            if it.checkState() == Qt.Checked:
                selected_charts.append(it.data(Qt.UserRole))
        return {
            "include_image": self.chk_img_overlay.isChecked(),
            "include_active_plot": self.chk_active_plot.isChecked(),
            "include_table": self.chk_summary_table.isChecked(),
            "charts": selected_charts,
        }


class NuclearFociAnalysisTab(QWidget):
    """
    Dedicated Tab 2 inside DLFluoresenceQuantifier for Focinator-style single-nucleus
    DNA damage foci counting, Green/Red colocalization, nuclear morphometry,
    interactive X/Y scatter plots, and multi-sheet Excel + multi-page PDF export.
    """
    def __init__(self, main_win):
        super().__init__(main_win)
        self.main_win = main_win

        # Per-image cached analysis results: {rec_name: {"labels": ..., "rows": ..., "overlay": ...}}
        self.cache = {}
        self.selected_nucleus_id = None
        self.xlim = None
        self.ylim = None
        self.pan_start = None
        self.drag_nuc_target = None  # ("manual", nid) or ("train", idx)
        self.drag_nuc_last_xy = None
        self.drag_nuc_orig_mask = None
        self.drag_nuc_offset = [0, 0]

        self.init_ui()

    def init_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # =====================================================================
        # LEFT CONTROLS SCROLL AREA (415 px)
        # =====================================================================
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(500)
        scroll.setMaximumWidth(570)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        root.addWidget(scroll)

        ctrl_panel = QWidget()
        ctrl_panel.setStyleSheet("""
            QWidget { font-size: 11.5px; }
            QGroupBox {
                font-size: 11.5px;
                font-weight: bold;
                color: #1f4e78;
                border: 1px solid #b0bec5;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QPushButton { padding: 5px 8px; font-weight: bold; }
        """)
        ctrl_layout = QVBoxLayout(ctrl_panel)
        ctrl_layout.setContentsMargins(6, 6, 8, 6)
        ctrl_layout.setSpacing(7)
        scroll.setWidget(ctrl_panel)

        # 1. Channel Mapping & Nuclei Source
        grp_ch = QGroupBox("1. Channel Mapping && Nuclei Segmentation")
        ch_lay = QVBoxLayout()
        ch_lay.setSpacing(5)

        r1 = QHBoxLayout()
        r1.addWidget(QLabel("Nuclei Channel (DAPI):"))
        self.combo_nuc_ch = QComboBox()
        self.combo_nuc_ch.addItems(["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"])
        self.combo_nuc_ch.setCurrentIndex(2)
        r1.addWidget(self.combo_nuc_ch)
        ch_lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("Foci Channel 1 (Green):"))
        self.combo_green_ch = QComboBox()
        self.combo_green_ch.addItems(["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"])
        self.combo_green_ch.setCurrentIndex(1)
        r2.addWidget(self.combo_green_ch)
        ch_lay.addLayout(r2)

        r3 = QHBoxLayout()
        r3.addWidget(QLabel("Foci Channel 2 (Red):"))
        self.combo_red_ch = QComboBox()
        self.combo_red_ch.addItems(["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"])
        self.combo_red_ch.setCurrentIndex(0)
        r3.addWidget(self.combo_red_ch)
        ch_lay.addLayout(r3)

        self.chk_use_tab1_masks = QCheckBox("Use Tab 1 Nuclei Masks (if already segmented/traced)")
        self.chk_use_tab1_masks.setChecked(True)
        ch_lay.addWidget(self.chk_use_tab1_masks)

        self.chk_exclude_borders = QCheckBox("Exclude Nuclei Touching Image Borders")
        self.chk_exclude_borders.setChecked(True)
        ch_lay.addWidget(self.chk_exclude_borders)

        r_area = QHBoxLayout()
        r_area.addWidget(QLabel("Auto Min Area (px) / Diam:"))
        self.spin_auto_min_area = QSpinBox()
        self.spin_auto_min_area.setRange(10, 50000)
        self.spin_auto_min_area.setValue(150)
        self.spin_auto_diam = QSpinBox()
        self.spin_auto_diam.setRange(6, 200)
        self.spin_auto_diam.setValue(25)
        r_area.addWidget(self.spin_auto_min_area)
        r_area.addWidget(self.spin_auto_diam)
        ch_lay.addLayout(r_area)

        grp_ch.setLayout(ch_lay)
        ctrl_layout.addWidget(grp_ch)

        # 2. Foci Detection & Colocalization Parameters (Focinator-style)
        grp_foci = QGroupBox("2. Foci Detection && Colocalization (Focinator)")
        f_lay = QVBoxLayout()
        f_lay.setSpacing(5)

        rf1 = QHBoxLayout()
        rf1.addWidget(QLabel("Typical Focus Radius (px):"))
        self.spin_focus_rad = QSpinBox()
        self.spin_focus_rad.setRange(1, 15)
        self.spin_focus_rad.setValue(2)
        rf1.addWidget(self.spin_focus_rad)
        f_lay.addLayout(rf1)

        rf2 = QHBoxLayout()
        rf2.addWidget(QLabel("Green Prominence (SNR x Noise):"))
        self.spin_green_snr = QDoubleSpinBox()
        self.spin_green_snr.setRange(0.5, 25.0)
        self.spin_green_snr.setSingleStep(0.5)
        self.spin_green_snr.setValue(3.5)
        rf2.addWidget(self.spin_green_snr)
        f_lay.addLayout(rf2)

        rf3 = QHBoxLayout()
        rf3.addWidget(QLabel("Red Prominence (SNR x Noise):"))
        self.spin_red_snr = QDoubleSpinBox()
        self.spin_red_snr.setRange(0.5, 25.0)
        self.spin_red_snr.setSingleStep(0.5)
        self.spin_red_snr.setValue(3.5)
        rf3.addWidget(self.spin_red_snr)
        f_lay.addLayout(rf3)

        rf_min = QHBoxLayout()
        rf_min.addWidget(QLabel("Min Raw Peak Int (G / R, 0=Auto):"))
        self.spin_g_min_int = QSpinBox()
        self.spin_g_min_int.setRange(0, 65535)
        self.spin_g_min_int.setValue(0)
        self.spin_r_min_int = QSpinBox()
        self.spin_r_min_int.setRange(0, 65535)
        self.spin_r_min_int.setValue(0)
        rf_min.addWidget(self.spin_g_min_int)
        rf_min.addWidget(self.spin_r_min_int)
        f_lay.addLayout(rf_min)

        rf_area = QHBoxLayout()
        rf_area.addWidget(QLabel("Focus Area px (Min / Max, 0=Off):"))
        self.spin_min_focus_area = QSpinBox()
        self.spin_min_focus_area.setRange(1, 5000)
        self.spin_min_focus_area.setValue(1)
        self.spin_min_focus_area.setToolTip("Minimum focus area in pixels (increase e.g. to 15-30 px to keep only large foci)")
        self.spin_max_focus_area = QSpinBox()
        self.spin_max_focus_area.setRange(0, 10000)
        self.spin_max_focus_area.setValue(0)
        self.spin_max_focus_area.setToolTip("Maximum focus area in pixels (0 = no upper limit)")
        rf_area.addWidget(self.spin_min_focus_area)
        rf_area.addWidget(self.spin_max_focus_area)
        f_lay.addLayout(rf_area)

        rf4 = QHBoxLayout()
        rf4.addWidget(QLabel("Max Coloc Distance (px):"))
        self.spin_coloc_dist = QDoubleSpinBox()
        self.spin_coloc_dist.setRange(0.5, 20.0)
        self.spin_coloc_dist.setSingleStep(0.5)
        self.spin_coloc_dist.setValue(3.0)
        rf4.addWidget(self.spin_coloc_dist)
        f_lay.addLayout(rf4)

        rf5 = QHBoxLayout()
        rf5.addWidget(QLabel("Positive Cell Cutoff (>= Foci):"))
        self.spin_pos_cutoff = QSpinBox()
        self.spin_pos_cutoff.setRange(1, 200)
        self.spin_pos_cutoff.setValue(5)
        rf5.addWidget(self.spin_pos_cutoff)
        f_lay.addLayout(rf5)

        rf6 = QHBoxLayout()
        rf6.addWidget(QLabel("Pan-Nuclear Area % / Signal SD:"))
        self.spin_pan_area_pct = QDoubleSpinBox()
        self.spin_pan_area_pct.setRange(10.0, 99.0)
        self.spin_pan_area_pct.setSingleStep(5.0)
        self.spin_pan_area_pct.setValue(50.0)
        self.spin_pan_area_pct.setToolTip("Minimum % of nuclear area above background to classify as Pan-nuclear / Diffuse")
        self.spin_pheno_snr = QDoubleSpinBox()
        self.spin_pheno_snr.setRange(1.0, 20.0)
        self.spin_pheno_snr.setSingleStep(0.5)
        self.spin_pheno_snr.setValue(3.0)
        self.spin_pheno_snr.setToolTip("Background SD multiplier for Green positive area fraction")
        rf6.addWidget(self.spin_pan_area_pct)
        rf6.addWidget(self.spin_pheno_snr)
        f_lay.addLayout(rf6)

        btn_run_curr = QPushButton("Detect Foci && Morphometry (Current Image)")
        btn_run_curr.setStyleSheet("background-color: #6a1b9a; color: white; padding: 6px;")
        btn_run_curr.clicked.connect(lambda: self.run_analysis(all_images=False))
        f_lay.addWidget(btn_run_curr)

        btn_run_all = QPushButton("Analyze ALL Loaded Images (Batch)")
        btn_run_all.setStyleSheet("background-color: #4a148c; color: white; padding: 6px;")
        btn_run_all.clicked.connect(lambda: self.run_analysis(all_images=True))
        f_lay.addWidget(btn_run_all)

        grp_foci.setLayout(f_lay)
        ctrl_layout.addWidget(grp_foci)

        # 3. Interactive Plot Configuration (Scatter Plot OR Frequency Histogram)
        grp_plot = QGroupBox("3. Interactive Plot (Scatter / Frequency Histogram)")
        p_lay = QVBoxLayout()
        p_lay.setSpacing(5)

        rp_type = QHBoxLayout()
        rp_type.addWidget(QLabel("Plot Type:"))
        self.combo_plot_type = QComboBox()
        self.combo_plot_type.addItems([
            "Scatter Plot (X vs Y)",
            "Frequency Histogram (1 Parameter)"
        ])
        self.combo_plot_type.currentIndexChanged.connect(self.on_plot_type_changed)
        rp_type.addWidget(self.combo_plot_type, stretch=1)
        p_lay.addLayout(rp_type)

        rp_scope = QHBoxLayout()
        rp_scope.addWidget(QLabel("Plot Data Scope:"))
        self.combo_plot_scope = QComboBox()
        self.combo_plot_scope.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_plot_scope.setMinimumContentsLength(18)
        self.combo_plot_scope.addItems(["Current Image Nuclei", "All Analyzed Images (Pooled)"])
        self.combo_plot_scope.currentIndexChanged.connect(self.refresh_scatter_plot)
        rp_scope.addWidget(self.combo_plot_scope, stretch=1)
        p_lay.addLayout(rp_scope)

        rpx = QHBoxLayout()
        self.lbl_x_param = QLabel("X-Axis Parameter:")
        rpx.addWidget(self.lbl_x_param)
        self.combo_x_param = QComboBox()
        self.combo_x_param.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_x_param.setMinimumContentsLength(18)
        for label, key in FOCI_PLOT_PARAMS:
            self.combo_x_param.addItem(label, key)
        self.combo_x_param.setCurrentIndex(6)  # Nucleus IntDen (DNA Content)
        self.combo_x_param.currentIndexChanged.connect(self.refresh_scatter_plot)
        rpx.addWidget(self.combo_x_param, stretch=1)
        p_lay.addLayout(rpx)

        # Scatter-only controls container
        self.scatter_opts_widget = QWidget()
        sc_opts_lay = QVBoxLayout(self.scatter_opts_widget)
        sc_opts_lay.setContentsMargins(0, 0, 0, 0)
        sc_opts_lay.setSpacing(5)

        rpy = QHBoxLayout()
        rpy.addWidget(QLabel("Y-Axis Parameter:"))
        self.combo_y_param = QComboBox()
        self.combo_y_param.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_y_param.setMinimumContentsLength(18)
        for label, key in FOCI_PLOT_PARAMS:
            self.combo_y_param.addItem(label, key)
        self.combo_y_param.setCurrentIndex(9)  # Colocalized Foci (G+R)
        self.combo_y_param.currentIndexChanged.connect(self.refresh_scatter_plot)
        rpy.addWidget(self.combo_y_param, stretch=1)
        sc_opts_lay.addLayout(rpy)

        rpc = QHBoxLayout()
        rpc.addWidget(QLabel("Color Points By:"))
        self.combo_c_param = QComboBox()
        self.combo_c_param.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo_c_param.setMinimumContentsLength(18)
        self.combo_c_param.addItem("None (Uniform Blue)", "")
        self.combo_c_param.addItem("Image / Condition (Categorical)", "__IMAGE_GROUP__")
        for label, key in FOCI_PLOT_PARAMS:
            self.combo_c_param.addItem(label, key)
        self.combo_c_param.setCurrentIndex(4)  # Circularity Index
        self.combo_c_param.currentIndexChanged.connect(self.refresh_scatter_plot)
        rpc.addWidget(self.combo_c_param, stretch=1)
        sc_opts_lay.addLayout(rpc)

        self.chk_show_reg = QCheckBox("Show Linear Regression && Correlation (r, p)")
        self.chk_show_reg.setChecked(True)
        self.chk_show_reg.stateChanged.connect(self.refresh_scatter_plot)
        sc_opts_lay.addWidget(self.chk_show_reg)
        p_lay.addWidget(self.scatter_opts_widget)

        # Histogram-only controls container
        self.hist_opts_widget = QWidget()
        h_opts_lay = QVBoxLayout(self.hist_opts_widget)
        h_opts_lay.setContentsMargins(0, 0, 0, 0)
        h_opts_lay.setSpacing(5)

        r_bins = QHBoxLayout()
        r_bins.addWidget(QLabel("Bins Mode:"))
        self.combo_hist_bin_mode = QComboBox()
        self.combo_hist_bin_mode.addItems([
            "Auto (Optimal)",
            "Manual (Number of Bins)",
            "Manual (Bin Width)",
            "Integer Steps (1 per Focus)"
        ])
        self.combo_hist_bin_mode.currentIndexChanged.connect(self.on_hist_bin_mode_changed)
        r_bins.addWidget(self.combo_hist_bin_mode, stretch=1)
        h_opts_lay.addLayout(r_bins)

        r_bin_val = QHBoxLayout()
        self.lbl_hist_bin_val = QLabel("Bins / Width:")
        r_bin_val.addWidget(self.lbl_hist_bin_val)
        self.spin_hist_bins = QSpinBox()
        self.spin_hist_bins.setRange(2, 200)
        self.spin_hist_bins.setValue(10)
        self.spin_hist_bins.setEnabled(False)
        self.spin_hist_bins.valueChanged.connect(self.refresh_scatter_plot)
        r_bin_val.addWidget(self.spin_hist_bins)

        self.spin_hist_bin_width = QDoubleSpinBox()
        self.spin_hist_bin_width.setRange(0.01, 1000000.0)
        self.spin_hist_bin_width.setDecimals(2)
        self.spin_hist_bin_width.setSingleStep(1.0)
        self.spin_hist_bin_width.setValue(1.0)
        self.spin_hist_bin_width.setVisible(False)
        self.spin_hist_bin_width.valueChanged.connect(self.refresh_scatter_plot)
        r_bin_val.addWidget(self.spin_hist_bin_width)
        h_opts_lay.addLayout(r_bin_val)

        r_hmode = QHBoxLayout()
        r_hmode.addWidget(QLabel("Y-Axis Metric:"))
        self.combo_hist_metric = QComboBox()
        self.combo_hist_metric.addItems([
            "Nuclei Count (Frequency)",
            "Percentage of Nuclei (%)"
        ])
        self.combo_hist_metric.currentIndexChanged.connect(self.refresh_scatter_plot)
        r_hmode.addWidget(self.combo_hist_metric, stretch=1)
        h_opts_lay.addLayout(r_hmode)

        self.chk_hist_group_by_img = QCheckBox("Compare Images Side-by-Side (when Pooled)")
        self.chk_hist_group_by_img.setChecked(True)
        self.chk_hist_group_by_img.stateChanged.connect(self.refresh_scatter_plot)
        h_opts_lay.addWidget(self.chk_hist_group_by_img)

        self.chk_hist_show_stats = QCheckBox("Show Mean && Median Lines")
        self.chk_hist_show_stats.setChecked(True)
        self.chk_hist_show_stats.stateChanged.connect(self.refresh_scatter_plot)
        h_opts_lay.addWidget(self.chk_hist_show_stats)

        self.hist_opts_widget.setVisible(False)
        p_lay.addWidget(self.hist_opts_widget)

        # Manual X and Y Axis Range Lock (shared by Scatter & Histogram)
        rpx_lim = QHBoxLayout()
        rpx_lim.setSpacing(4)
        lbl_x_rng = QLabel("X Range:")
        lbl_x_rng.setFixedWidth(56)
        rpx_lim.addWidget(lbl_x_rng)
        self.edit_x_min = QLineEdit()
        self.edit_x_min.setPlaceholderText("Auto")
        self.edit_x_min.setFixedWidth(52)
        self.edit_x_min.returnPressed.connect(self.refresh_scatter_plot)
        rpx_lim.addWidget(self.edit_x_min)
        rpx_lim.addWidget(QLabel("-"))
        self.edit_x_max = QLineEdit()
        self.edit_x_max.setPlaceholderText("Auto")
        self.edit_x_max.setFixedWidth(52)
        self.edit_x_max.returnPressed.connect(self.refresh_scatter_plot)
        rpx_lim.addWidget(self.edit_x_max)
        rpx_lim.addStretch()
        p_lay.addLayout(rpx_lim)

        rpy_lim = QHBoxLayout()
        rpy_lim.setSpacing(4)
        lbl_y_rng = QLabel("Y Range:")
        lbl_y_rng.setFixedWidth(56)
        rpy_lim.addWidget(lbl_y_rng)
        self.edit_y_min = QLineEdit()
        self.edit_y_min.setPlaceholderText("Auto")
        self.edit_y_min.setFixedWidth(52)
        self.edit_y_min.returnPressed.connect(self.refresh_scatter_plot)
        rpy_lim.addWidget(self.edit_y_min)
        rpy_lim.addWidget(QLabel("-"))
        self.edit_y_max = QLineEdit()
        self.edit_y_max.setPlaceholderText("Auto")
        self.edit_y_max.setFixedWidth(52)
        self.edit_y_max.returnPressed.connect(self.refresh_scatter_plot)
        rpy_lim.addWidget(self.edit_y_max)

        btn_apply_lim = QPushButton("Apply")
        btn_apply_lim.setFixedWidth(56)
        btn_apply_lim.setStyleSheet("text-align: center; padding: 3px 4px;")
        btn_apply_lim.setToolTip("Lock X and Y axis limits across all images")
        btn_apply_lim.clicked.connect(self.refresh_scatter_plot)
        rpy_lim.addWidget(btn_apply_lim)

        btn_auto_lim = QPushButton("Auto")
        btn_auto_lim.setFixedWidth(52)
        btn_auto_lim.setStyleSheet("text-align: center; padding: 3px 4px;")
        btn_auto_lim.setToolTip("Reset X and Y axis limits to automatic scaling")
        btn_auto_lim.clicked.connect(self.reset_scatter_axis_limits)
        rpy_lim.addWidget(btn_auto_lim)
        rpy_lim.addStretch()
        p_lay.addLayout(rpy_lim)

        grp_plot.setLayout(p_lay)
        ctrl_layout.addWidget(grp_plot)

        # 4. Export Excel & PDF Report
        grp_exp = QGroupBox("4. Export Foci Excel && PDF Report")
        e_lay = QVBoxLayout()
        e_lay.setSpacing(5)

        btn_exp_xlsx = QPushButton("Export Single-Nucleus Data to Excel (.xlsx)")
        btn_exp_xlsx.setStyleSheet("background-color: #2e7d32; color: white;")
        btn_exp_xlsx.clicked.connect(self.export_foci_excel)
        e_lay.addWidget(btn_exp_xlsx)

        btn_exp_pdf = QPushButton("Export Visual && Scatter Report to PDF (.pdf)")
        btn_exp_pdf.setStyleSheet("background-color: #c62828; color: white;")
        btn_exp_pdf.clicked.connect(self.export_foci_pdf)
        e_lay.addWidget(btn_exp_pdf)

        grp_exp.setLayout(e_lay)
        ctrl_layout.addWidget(grp_exp)

        self.lbl_summary = QLabel("Run detection to inspect single-nucleus foci & morphometry.")
        self.lbl_summary.setStyleSheet("background-color: #2D1B3D; color: #E1BEE7; border: 1px solid #6A1B9A; padding: 7px; border-radius: 4px; font-weight: bold;")
        self.lbl_summary.setWordWrap(True)
        ctrl_layout.addWidget(self.lbl_summary)
        ctrl_layout.addStretch()

        # =====================================================================
        # RIGHT / CENTER WORKSPACE: IMAGE + SCATTER PLOT (TOP) & TABLE (BOTTOM)
        # =====================================================================
        right_splitter = QSplitter(Qt.Vertical)
        root.addWidget(right_splitter, stretch=1)

        top_widget = QWidget()
        top_layout = QVBoxLayout(top_widget)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(4)

        # Overlay Toggle Bar
        ov_bar = QHBoxLayout()
        self.chk_show_nuc_ids = QCheckBox("Nucleus IDs")
        self.chk_show_nuc_ids.setChecked(True)
        self.chk_show_nuc_ids.stateChanged.connect(self.refresh_image_canvas)

        self.chk_show_g_foci = QCheckBox("Green-Channel Foci (White)")
        self.chk_show_g_foci.setStyleSheet("color: #FFFFFF; font-weight: bold;")
        self.chk_show_g_foci.setChecked(True)
        self.chk_show_g_foci.stateChanged.connect(self.refresh_image_canvas)

        self.chk_show_r_foci = QCheckBox("Red-Channel Foci (Dark Green)")
        self.chk_show_r_foci.setStyleSheet("color: #66BB6A; font-weight: bold;")
        self.chk_show_r_foci.setChecked(True)
        self.chk_show_r_foci.stateChanged.connect(self.refresh_image_canvas)

        self.chk_show_coloc_foci = QCheckBox("Colocalized Foci (Yellow Diamond)")
        self.chk_show_coloc_foci.setStyleSheet("color: #FFEA00; font-weight: bold;")
        self.chk_show_coloc_foci.setChecked(True)
        self.chk_show_coloc_foci.stateChanged.connect(self.refresh_image_canvas)

        self.chk_color_by_pheno = QCheckBox("Color Contours by Phenotype")
        self.chk_color_by_pheno.setStyleSheet("color: #FF80AB; font-weight: bold;")
        self.chk_color_by_pheno.setChecked(True)
        self.chk_color_by_pheno.stateChanged.connect(self.refresh_image_canvas)

        self.chk_center_on_select = QCheckBox("Center Selected Nucleus")
        self.chk_center_on_select.setStyleSheet("color: #80D8FF; font-weight: bold;")
        self.chk_center_on_select.setChecked(True)

        btn_reset_z = QPushButton("Reset Zoom")
        btn_reset_z.clicked.connect(self.reset_zoom)

        ov_bar.addWidget(self.chk_show_nuc_ids)
        ov_bar.addWidget(self.chk_color_by_pheno)
        ov_bar.addWidget(self.chk_center_on_select)
        ov_bar.addWidget(self.chk_show_g_foci)
        ov_bar.addWidget(self.chk_show_r_foci)
        ov_bar.addWidget(self.chk_show_coloc_foci)
        ov_bar.addStretch()
        ov_bar.addWidget(btn_reset_z)
        top_layout.addLayout(ov_bar)

        # Dual Canvas: Left = Segmented Nuclei & Foci Overlay, Right = Interactive Scatter Plot
        canvases_layout = QHBoxLayout()
        canvases_layout.setSpacing(6)

        self.fig_img = Figure(facecolor="#181818")
        self.canvas_img = FigureCanvas(self.fig_img)
        self.ax_img = self.fig_img.add_subplot(111)
        self.ax_img.axis("off")
        self.fig_img.subplots_adjust(left=0, right=1, top=1, bottom=0)
        canvases_layout.addWidget(self.canvas_img, stretch=3)

        self.canvas_img.mpl_connect("scroll_event", self.on_scroll_zoom)
        self.canvas_img.mpl_connect("button_press_event", self.on_mouse_press)
        self.canvas_img.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.canvas_img.mpl_connect("button_release_event", self.on_mouse_release)

        self.fig_plot = Figure(facecolor="#ffffff")
        self.canvas_plot = FigureCanvas(self.fig_plot)
        self.ax_plot = self.fig_plot.add_subplot(111)
        canvases_layout.addWidget(self.canvas_plot, stretch=2)

        top_layout.addLayout(canvases_layout, stretch=1)
        right_splitter.addWidget(top_widget)

        # Bottom Single-Nucleus Table
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.itemSelectionChanged.connect(self.on_table_row_selected)
        right_splitter.addWidget(self.table)
        right_splitter.setSizes([560, 270])

    # -------------------------------------------------------------------------
    # SYNC & ZOOM HANDLERS
    # -------------------------------------------------------------------------
    def on_active_image_changed(self):
        self.selected_nucleus_id = None
        if self.main_win.current_idx >= 0:
            rec = self.main_win.records[self.main_win.current_idx]
            h, w = rec.shape
            self.xlim = (0, w)
            self.ylim = (h, 0)
        self.refresh_image_canvas()
        self.refresh_table()
        self.refresh_scatter_plot()

    def reset_zoom(self):
        if self.main_win.current_idx < 0:
            return
        h, w = self.main_win.records[self.main_win.current_idx].shape
        self.xlim = (0, w)
        self.ylim = (h, 0)
        self.refresh_image_canvas()

    def on_scroll_zoom(self, event):
        if self.main_win.current_idx < 0 or event.inaxes != self.ax_img:
            return
        if event.xdata is None or event.ydata is None:
            return
        scale = 1.0 / 1.25 if event.button == "up" else 1.25
        cur_x = self.ax_img.get_xlim()
        cur_y = self.ax_img.get_ylim()
        new_w = (cur_x[1] - cur_x[0]) * scale
        new_h = (cur_y[0] - cur_y[1]) * scale
        relx = (cur_x[1] - event.xdata) / (cur_x[1] - cur_x[0])
        rely = (cur_y[0] - event.ydata) / (cur_y[0] - cur_y[1])
        h, w = self.main_win.records[self.main_win.current_idx].shape
        x0 = max(0, event.xdata - new_w * (1 - relx))
        x1 = min(w, event.xdata + new_w * relx)
        y1 = min(h, event.ydata + new_h * rely)
        y0 = max(0, event.ydata - new_h * (1 - rely))
        if (x1 - x0) > 10 and (y1 - y0) > 10:
            self.xlim = (x0, x1)
            self.ylim = (y1, y0)
            self.ax_img.set_xlim(self.xlim)
            self.ax_img.set_ylim(self.ylim)
            self.canvas_img.draw_idle()

    def on_mouse_press(self, event):
        if self.main_win.current_idx < 0 or event.inaxes != self.ax_img:
            return
        if event.xdata is None or event.ydata is None:
            return
        # Double-click on a nucleus in the image selects its corresponding row in the table below
        if event.button == 1 and getattr(event, "dblclick", False):
            rec = self.main_win.records[self.main_win.current_idx]
            cached = self.cache.get(rec.name)
            if cached is not None:
                labels = cached["labels"]
                ix = int(np.clip(round(event.xdata), 0, labels.shape[1] - 1))
                iy = int(np.clip(round(event.ydata), 0, labels.shape[0] - 1))
                clicked_nid = int(labels[iy, ix])
                if clicked_nid > 0:
                    for r_i in range(self.table.rowCount()):
                        it = self.table.item(r_i, 1)
                        if it is not None and int(it.text()) == clicked_nid:
                            self.table.selectRow(r_i)
                            self.table.scrollToItem(it)
                            return
        if event.button in (1, 2, 3):
            self.pan_start = (event.xdata, event.ydata)

    def on_mouse_move(self, event):
        if self.pan_start is not None and event.inaxes == self.ax_img and event.xdata is not None and event.ydata is not None:
            dx = self.pan_start[0] - event.xdata
            dy = self.pan_start[1] - event.ydata
            cx = self.ax_img.get_xlim()
            cy = self.ax_img.get_ylim()
            self.xlim = (cx[0] + dx, cx[1] + dx)
            self.ylim = (cy[0] + dy, cy[1] + dy)
            self.ax_img.set_xlim(self.xlim)
            self.ax_img.set_ylim(self.ylim)
            self.canvas_img.draw_idle()

    def on_mouse_release(self, event):
        if event.button in (1, 2, 3):
            self.pan_start = None

    # -------------------------------------------------------------------------
    # RUN FOCI & MORPHOMETRY ANALYSIS
    # -------------------------------------------------------------------------
    def run_analysis(self, all_images=False):
        if self.main_win.current_idx < 0 or not self.main_win.records:
            QMessageBox.information(self, "No Images", "Load microscopy images first.")
            return

        if all_images:
            targets = self.main_win.get_checked_records()
            if not targets:
                QMessageBox.warning(self, "Nessuna immagine selezionata", "Spunta almeno un'immagine nella galleria a destra.")
                return
        else:
            targets = [self.main_win.records[self.main_win.current_idx]]
        self.main_win.lbl_status.setText("Analyzing single-nucleus morphometry and DNA damage foci...")
        QApplication.processEvents()

        nuc_ch = self.combo_nuc_ch.currentIndex()
        g_ch = self.combo_green_ch.currentIndex()
        r_ch = self.combo_red_ch.currentIndex()
        use_tab1 = self.chk_use_tab1_masks.isChecked()
        excl_bord = self.chk_exclude_borders.isChecked()
        min_area = self.spin_auto_min_area.value()
        min_circ = self.main_win.spin_min_circ.value() / 100.0
        sep_diam = self.spin_auto_diam.value()
        f_rad = self.spin_focus_rad.value()
        g_snr = self.spin_green_snr.value()
        r_snr = self.spin_red_snr.value()
        g_min = self.spin_g_min_int.value()
        r_min = self.spin_r_min_int.value()
        min_f_area = self.spin_min_focus_area.value()
        max_f_area = self.spin_max_focus_area.value()
        c_dist = self.spin_coloc_dist.value()
        pos_cut = self.spin_pos_cutoff.value()
        pan_pct = self.spin_pan_area_pct.value()
        ph_snr = self.spin_pheno_snr.value()

        for rec in targets:
            labels, rows, overlay = analyze_single_image_foci(
                rec,
                nuc_ch_idx=nuc_ch,
                green_ch_idx=g_ch,
                red_ch_idx=r_ch,
                use_existing_masks=use_tab1,
                exclude_border_nuclei=excl_bord,
                min_nuc_area=min_area,
                min_nuc_circ=min_circ,
                sep_diam=sep_diam,
                focus_radius=f_rad,
                green_snr=g_snr,
                red_snr=r_snr,
                green_min_int=g_min,
                red_min_int=r_min,
                min_focus_area=min_f_area,
                max_focus_area=max_f_area,
                coloc_max_dist=c_dist,
                pos_foci_cutoff=pos_cut,
                pan_area_pct=pan_pct,
                pheno_snr_mult=ph_snr
            )
            self.cache[rec.name] = {"labels": labels, "rows": rows, "overlay": overlay}
            if rec.nuclei_mask is None or rec.nuclei_mask.max() == 0:
                rec.nuclei_mask = labels.copy()

        self.selected_nucleus_id = None
        self.refresh_image_canvas()
        self.refresh_table()
        self.refresh_scatter_plot()

        curr_rec = self.main_win.records[self.main_win.current_idx]
        curr_data = self.cache.get(curr_rec.name, {"rows": []})["rows"]
        n_nuc = len(curr_data)
        if n_nuc > 0:
            mean_g = np.mean([r["Foci Green"] for r in curr_data])
            mean_r = np.mean([r["Foci Red"] for r in curr_data])
            mean_c = np.mean([r["Colocalized Foci"] for r in curr_data])
            n_foci_p = sum(1 for r in curr_data if r["Cell Phenotype"] == "Foci-positive")
            n_pan_p = sum(1 for r in curr_data if r["Cell Phenotype"] == "Pan-nuclear / Diffuse")
            n_mix_p = sum(1 for r in curr_data if r["Cell Phenotype"] == "Mixed (Diffuse + Foci)")
            n_neg_p = sum(1 for r in curr_data if r["Cell Phenotype"] == "Negative")
            self.lbl_summary.setText(
                f"{curr_rec.name}: {n_nuc} nuclei | Foci+: {n_foci_p} ({n_foci_p/n_nuc*100:.1f}%) | "
                f"Pan-nuclear: {n_pan_p} ({n_pan_p/n_nuc*100:.1f}%) | Mixed: {n_mix_p} | Neg: {n_neg_p}\n"
                f"Mean Green Foci: {mean_g:.2f} | Mean Red Foci: {mean_r:.2f} | Mean Coloc: {mean_c:.2f}"
            )
        else:
            self.lbl_summary.setText(f"{curr_rec.name}: 0 valid nuclei found (adjust Min Area or Nuclei Channel).")

        self.main_win.lbl_status.setText("Single-nucleus foci & morphometry analysis complete.")

    # -------------------------------------------------------------------------
    # IMAGE OVERLAY RENDERING
    # -------------------------------------------------------------------------
    def refresh_image_canvas(self):
        self.ax_img.clear()
        self.ax_img.axis("off")

        if self.main_win.current_idx < 0:
            self.canvas_img.draw()
            return

        rec = self.main_win.records[self.main_win.current_idx]
        comp = self.main_win.build_rgb_array(
            rec,
            use_r=self.main_win.chk_r.isChecked(),
            use_g=self.main_win.chk_g.isChecked(),
            use_b=self.main_win.chk_b.isChecked()
        )
        self.ax_img.imshow(comp)
        self.ax_img.text(
            0.015, 0.985, rec.name,
            transform=self.ax_img.transAxes,
            color="#FFFFFF", fontsize=11, fontweight="bold",
            ha="left", va="top", zorder=20,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#000000", alpha=0.65, edgecolor="#90CAF9", linewidth=0.9)
        )

        cached = self.cache.get(rec.name)
        if cached is not None:
            labels = cached["labels"]
            ov = cached["overlay"]

            pheno_map = ov.get("phenotypes", {})
            for nid in range(1, labels.max() + 1):
                n_bin = (labels == nid).astype(np.uint8)
                if n_bin.sum() == 0:
                    continue
                is_sel = (nid == self.selected_nucleus_id)
                ph = pheno_map.get(nid, "Negative")
                base_col = PHENOTYPE_COLORS.get(ph, "#00e5ff") if self.chk_color_by_pheno.isChecked() else "#00e5ff"
                edge_col = "#ffff00" if is_sel else base_col
                lw = 3.2 if is_sel else 1.5
                contours, _ = cv2.findContours(n_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    cnt = cnt.squeeze()
                    if cnt.ndim == 2:
                        if is_sel:
                            # Outer dark halo + bright yellow highlight contour for instant visibility
                            self.ax_img.plot(cnt[:, 0], cnt[:, 1], color="#000000", linewidth=5.2, zorder=8)
                        self.ax_img.plot(cnt[:, 0], cnt[:, 1], color=edge_col, linewidth=lw, zorder=9 if is_sel else 4)

                if nid in ov["centroids"]:
                    cx, cy = ov["centroids"][nid]
                    if is_sel:
                        self.ax_img.scatter(
                            [cx], [cy], s=260, facecolors="none", edgecolors="#ffff00",
                            linewidths=2.2, linestyle="--", zorder=10
                        )
                        self.ax_img.text(
                            cx, cy - 14, f"#{nid} [{ph}]", color="#ffff00", fontsize=9.5, fontweight="bold",
                            ha="center", va="bottom", zorder=11,
                            bbox=dict(boxstyle="round,pad=0.2", facecolor="#111111", alpha=0.88, edgecolor="#ffff00", linewidth=1.2)
                        )
                    elif self.chk_show_nuc_ids.isChecked():
                        self.ax_img.text(
                            cx, cy, f"#{nid}", color="white", fontsize=8, fontweight="bold",
                            ha="center", va="center", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.55, edgecolor=base_col, linewidth=0.7)
                        )

            if self.chk_show_g_foci.isChecked() and ov["green_only"]:
                pts = np.array(ov["green_only"])
                self.ax_img.scatter(pts[:, 0], pts[:, 1], s=32, facecolors="none", edgecolors="#ffffff", linewidths=1.4, label="Green-Ch Foci")

            if self.chk_show_r_foci.isChecked() and ov["red_only"]:
                pts = np.array(ov["red_only"])
                self.ax_img.scatter(pts[:, 0], pts[:, 1], s=32, facecolors="none", edgecolors="#006400", linewidths=1.6, label="Red-Ch Foci")

            if self.chk_show_coloc_foci.isChecked() and ov["coloc"]:
                pts = np.array(ov["coloc"])
                self.ax_img.scatter(pts[:, 0], pts[:, 1], s=44, marker="D", facecolors="#ffea00", edgecolors="#000000", linewidths=0.9, label="Coloc (G+R)")

        if self.xlim is not None and self.ylim is not None:
            self.ax_img.set_xlim(self.xlim)
            self.ax_img.set_ylim(self.ylim)

        self.canvas_img.draw()

    # -------------------------------------------------------------------------
    # SINGLE-NUCLEUS DATA TABLE
    # -------------------------------------------------------------------------
    def refresh_table(self):
        self.table.clear()
        self.table.setRowCount(0)
        self.table.setColumnCount(0)

        if self.main_win.current_idx < 0:
            return
        rec = self.main_win.records[self.main_win.current_idx]
        cached = self.cache.get(rec.name)
        if not cached or not cached["rows"]:
            return

        rows = cached["rows"]
        cols = list(rows[0].keys())
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rows))

        self.table.blockSignals(True)
        for r_idx, row_dict in enumerate(rows):
            nid_val = int(row_dict["Nucleus ID"])
            for c_idx, col_name in enumerate(cols):
                val = row_dict[col_name]
                if col_name == "Cell Phenotype":
                    # Put an invisible sorting/selection item underneath + an interactive QComboBox on top
                    item = QTableWidgetItem(str(val))
                    item.setTextAlignment(Qt.AlignCenter)
                    self.table.setItem(r_idx, c_idx, item)

                    combo_ph = QComboBox()
                    combo_ph.addItems(PHENOTYPE_OPTIONS)
                    if str(val) not in PHENOTYPE_OPTIONS:
                        combo_ph.addItem(str(val))
                    combo_ph.setCurrentText(str(val))
                    ph_col = PHENOTYPE_COLORS.get(str(val), "#90CAF9")
                    combo_ph.setStyleSheet(
                        f"QComboBox {{ color: {ph_col}; font-weight: bold; background-color: #1A1A1D; border: 1px solid {ph_col}; padding: 1px 4px; }}"
                    )
                    combo_ph.currentTextChanged.connect(
                        lambda new_ph, r_i=r_idx, n_id=nid_val, cb=combo_ph: self.on_phenotype_changed(r_i, n_id, new_ph, cb)
                    )
                    self.table.setCellWidget(r_idx, c_idx, combo_ph)
                else:
                    item = QTableWidgetItem(str(val))
                    item.setTextAlignment(Qt.AlignCenter)
                    if col_name == "Colocalized Foci" and isinstance(val, (int, float)) and val > 0:
                        item.setBackground(QColor("#3E3514"))
                    self.table.setItem(r_idx, c_idx, item)
        self.table.blockSignals(False)

        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)

    def on_phenotype_changed(self, row_idx, nid, new_pheno, combo_widget):
        if self.main_win.current_idx < 0:
            return
        rec = self.main_win.records[self.main_win.current_idx]
        cached = self.cache.get(rec.name)
        if not cached:
            return
        for r in cached["rows"]:
            if int(r["Nucleus ID"]) == nid:
                r["Cell Phenotype"] = new_pheno
                break
        if "phenotypes" in cached["overlay"]:
            cached["overlay"]["phenotypes"][nid] = new_pheno

        it = self.table.item(row_idx, 2)
        if it is not None:
            it.setText(new_pheno)

        ph_col = PHENOTYPE_COLORS.get(new_pheno, "#90CAF9")
        combo_widget.setStyleSheet(
            f"QComboBox {{ color: {ph_col}; font-weight: bold; background-color: #1A1A1D; border: 1px solid {ph_col}; padding: 1px 4px; }}"
        )
        self.selected_nucleus_id = nid
        self.refresh_image_canvas()
        self.refresh_scatter_plot()

    def center_view_on_nucleus(self, nid):
        if self.main_win.current_idx < 0:
            return
        rec = self.main_win.records[self.main_win.current_idx]
        cached = self.cache.get(rec.name)
        if not cached or nid not in cached["overlay"]["centroids"]:
            return
        cx, cy = cached["overlay"]["centroids"][nid]
        h, w = rec.shape

        # Keep current zoom window size (or zoom in gently if currently showing the entire large field)
        if self.xlim is not None and self.ylim is not None:
            cur_w = abs(self.xlim[1] - self.xlim[0])
            cur_h = abs(self.ylim[0] - self.ylim[1])
        else:
            cur_w, cur_h = float(w), float(h)

        # If currently at full-field zoom (>85% of image), zoom to a comfortable 45% window around the nucleus
        if cur_w > 0.85 * w and cur_h > 0.85 * h and min(w, h) > 250:
            target_w = max(180.0, w * 0.45)
            target_h = max(180.0, h * 0.45)
        else:
            target_w = cur_w
            target_h = cur_h

        x0 = max(0.0, cx - target_w / 2.0)
        x1 = min(float(w), x0 + target_w)
        if x1 - x0 < target_w:
            x0 = max(0.0, x1 - target_w)

        y0 = max(0.0, cy - target_h / 2.0)
        y1 = min(float(h), y0 + target_h)
        if y1 - y0 < target_h:
            y0 = max(0.0, y1 - target_h)

        self.xlim = (x0, x1)
        self.ylim = (y1, y0)

    def on_table_row_selected(self):
        selected = self.table.selectedItems()
        if not selected:
            return
        row_idx = selected[0].row()
        nid_item = self.table.item(row_idx, 1)  # Column 1 is Nucleus ID
        if nid_item is not None:
            try:
                self.selected_nucleus_id = int(nid_item.text())
                if self.chk_center_on_select.isChecked():
                    self.center_view_on_nucleus(self.selected_nucleus_id)
                self.refresh_image_canvas()
                self.refresh_scatter_plot()
            except ValueError:
                pass

    # -------------------------------------------------------------------------
    # INTERACTIVE X/Y SCATTER PLOT
    # -------------------------------------------------------------------------
    def reset_scatter_axis_limits(self):
        self.edit_x_min.clear()
        self.edit_x_max.clear()
        self.edit_y_min.clear()
        self.edit_y_max.clear()
        self.refresh_scatter_plot()

    @staticmethod
    def _parse_axis_bound(txt):
        s = txt.strip().replace(",", ".")
        if not s:
            return None
        try:
            val = float(s)
            return val if np.isfinite(val) else None
        except ValueError:
            return None

    def get_plot_dataframe(self):
        if self.main_win.current_idx < 0:
            return pd.DataFrame()
        # Always calibrate Nuclear Health Index (%) against the FIRST analyzed image (Control baseline)
        all_calibrated = self.collect_all_cached_rows()
        if not all_calibrated:
            return pd.DataFrame()
        df_all = pd.DataFrame(all_calibrated)
        if self.combo_plot_scope.currentIndex() == 0:
            rec = self.main_win.records[self.main_win.current_idx]
            return df_all[df_all["Image"] == rec.name].copy()
        return df_all

    def on_plot_type_changed(self, idx):
        is_hist = (idx == 1)
        self.scatter_opts_widget.setVisible(not is_hist)
        self.hist_opts_widget.setVisible(is_hist)
        self.lbl_x_param.setText("Parameter (X-Axis):" if is_hist else "X-Axis Parameter:")
        self.refresh_scatter_plot()

    def on_hist_bin_mode_changed(self, idx):
        # 0 = Auto, 1 = Manual Count, 2 = Manual Width, 3 = Integer Steps
        self.spin_hist_bins.setVisible(idx in (0, 1))
        self.spin_hist_bins.setEnabled(idx == 1)
        self.spin_hist_bin_width.setVisible(idx == 2)
        if idx == 1:
            self.lbl_hist_bin_val.setText("Number of Bins:")
        elif idx == 2:
            self.lbl_hist_bin_val.setText("Bin Width:")
        elif idx == 3:
            self.lbl_hist_bin_val.setText("Step Size: 1 (Integer)")
        else:
            self.lbl_hist_bin_val.setText("Bins (Auto):")
        self.refresh_scatter_plot()

    def _compute_histogram_bins(self, values, x_min_user=None, x_max_user=None):
        mode = self.combo_hist_bin_mode.currentIndex()
        vmin = float(x_min_user) if x_min_user is not None else float(np.min(values))
        vmax = float(x_max_user) if x_max_user is not None else float(np.max(values))
        if vmax <= vmin:
            vmax = vmin + 1.0

        if mode == 1:
            n_bins = int(self.spin_hist_bins.value())
            return np.linspace(vmin, vmax, n_bins + 1)
        elif mode == 2:
            bw = float(self.spin_hist_bin_width.value())
            if bw <= 0:
                bw = 1.0
            edges = np.arange(vmin, vmax + bw, bw)
            if len(edges) < 2:
                edges = np.array([vmin, vmin + bw])
            return edges
        elif mode == 3:
            lo_i = int(np.floor(vmin))
            hi_i = int(np.ceil(vmax))
            return np.arange(lo_i - 0.5, hi_i + 1.5, 1.0)
        else:
            if x_min_user is not None or x_max_user is not None:
                return np.histogram_bin_edges(values, bins="auto", range=(vmin, vmax))
            return np.histogram_bin_edges(values, bins="auto")

    def _draw_histogram_on_axes(self, ax, df, x_label, x_key, x_min_user=None, x_max_user=None, y_min_user=None, y_max_user=None):
        if df.empty or x_key not in df.columns:
            ax.text(0.5, 0.5, "Run Foci Detection to view\nnuclear parameter distributions",
                    ha="center", va="center", color="#607d8b", fontsize=11)
            ax.axis("off")
            return

        x_all = pd.to_numeric(df[x_key], errors="coerce").values
        valid = np.isfinite(x_all)
        df_valid = df.iloc[valid].copy()
        x_all = x_all[valid]
        if len(x_all) == 0:
            return

        bin_edges = self._compute_histogram_bins(x_all, x_min_user, x_max_user)
        use_pct = (self.combo_hist_metric.currentIndex() == 1)
        is_pooled = (self.combo_plot_scope.currentIndex() == 1)
        group_by_img = is_pooled and self.chk_hist_group_by_img.isChecked() and ("Image" in df_valid.columns)

        palette = ["#1565c0", "#d32f2f", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f", "#ad1457", "#4e342e"]

        if group_by_img:
            unique_imgs = list(dict.fromkeys(df_valid["Image"].tolist()))
            series_list = []
            labels_list = []
            colors_list = []
            weights_list = []
            for idx_img, img_name in enumerate(unique_imgs):
                vals_i = pd.to_numeric(df_valid.loc[df_valid["Image"] == img_name, x_key], errors="coerce").dropna().values
                if len(vals_i) == 0:
                    continue
                short_name = img_name if len(img_name) <= 20 else img_name[:17] + "..."
                series_list.append(vals_i)
                labels_list.append(f"{short_name} (n={len(vals_i)}, med={np.median(vals_i):.2g})")
                colors_list.append(palette[idx_img % len(palette)])
                if use_pct:
                    weights_list.append(np.ones_like(vals_i, dtype=float) * (100.0 / len(vals_i)))
                else:
                    weights_list.append(np.ones_like(vals_i, dtype=float))

            if series_list:
                ax.hist(
                    series_list, bins=bin_edges, weights=weights_list,
                    color=colors_list, label=labels_list,
                    edgecolor="#263238", linewidth=0.7, alpha=0.85
                )
                ax.legend(loc="best", fontsize=7.5, framealpha=0.88)
        else:
            weights = np.ones_like(x_all, dtype=float) * (100.0 / len(x_all)) if use_pct else None
            counts, edges, patches = ax.hist(
                x_all, bins=bin_edges, weights=weights,
                color="#1565c0", edgecolor="#0d47a1", linewidth=0.9, alpha=0.82
            )
            # Annotate bar values if <= 25 bins
            if len(counts) <= 25:
                for cnt, left_e, right_e in zip(counts, edges[:-1], edges[1:]):
                    if cnt > 0:
                        txt_v = f"{cnt:.1f}%" if use_pct else f"{int(round(cnt))}"
                        ax.text(
                            0.5 * (left_e + right_e), cnt, txt_v,
                            ha="center", va="bottom", fontsize=7.5, color="#1f4e78", fontweight="bold"
                        )

            if self.chk_hist_show_stats.isChecked():
                mean_v = float(np.mean(x_all))
                med_v = float(np.median(x_all))
                ax.axvline(mean_v, color="#d32f2f", linestyle="--", linewidth=1.6, label=f"Mean = {mean_v:.2f}")
                ax.axvline(med_v, color="#2e7d32", linestyle="-.", linewidth=1.6, label=f"Median = {med_v:.2f}")
                ax.legend(loc="best", fontsize=8, framealpha=0.88)

            # Highlight selected nucleus value on histogram if in single-image mode
            if not is_pooled and self.selected_nucleus_id is not None:
                sel_sub = df_valid[df_valid["Nucleus ID"] == self.selected_nucleus_id]
                if not sel_sub.empty:
                    sx = float(sel_sub.iloc[0][x_key])
                    ax.axvline(sx, color="#ff6f00", linestyle=":", linewidth=2.0)

        if x_min_user is not None or x_max_user is not None:
            cur_xmin, cur_xmax = ax.get_xlim()
            lo = x_min_user if x_min_user is not None else cur_xmin
            hi = x_max_user if x_max_user is not None else cur_xmax
            if lo < hi:
                ax.set_xlim(lo, hi)

        if y_min_user is not None or y_max_user is not None:
            cur_ymin, cur_ymax = ax.get_ylim()
            lo = y_min_user if y_min_user is not None else cur_ymin
            hi = y_max_user if y_max_user is not None else cur_ymax
            if lo < hi:
                ax.set_ylim(lo, hi)

        n_bins_used = len(bin_edges) - 1
        y_axis_lbl = "Percentage of Nuclei (%)" if use_pct else "Number of Nuclei"
        ax.set_xlabel(x_label, fontsize=9.5, fontweight="bold", color="#1f4e78")
        ax.set_ylabel(y_axis_lbl, fontsize=9.5, fontweight="bold", color="#1f4e78")
        ax.set_title(
            f"Distribution of {x_label}\n(n = {len(x_all)} nuclei, {n_bins_used} bins, Mean = {np.mean(x_all):.2f}, SD = {np.std(x_all):.2f})",
            fontsize=9.2, fontweight="bold", color="#263238"
        )
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)
        ax.tick_params(labelsize=8.5)

    def refresh_scatter_plot(self):
        self.fig_plot.clear()
        self.ax_plot = self.fig_plot.add_subplot(111)

        df = self.get_plot_dataframe()
        x_label = self.combo_x_param.currentText()
        x_key = self.combo_x_param.currentData()

        x_min_user = self._parse_axis_bound(self.edit_x_min.text())
        x_max_user = self._parse_axis_bound(self.edit_x_max.text())
        y_min_user = self._parse_axis_bound(self.edit_y_min.text())
        y_max_user = self._parse_axis_bound(self.edit_y_max.text())

        # Branch to Frequency Histogram if selected
        if self.combo_plot_type.currentIndex() == 1:
            self._draw_histogram_on_axes(
                self.ax_plot, df, x_label, x_key,
                x_min_user=x_min_user, x_max_user=x_max_user,
                y_min_user=y_min_user, y_max_user=y_max_user
            )
            self.fig_plot.tight_layout()
            self.canvas_plot.draw()
            return

        y_label = self.combo_y_param.currentText()
        y_key = self.combo_y_param.currentData()
        c_label = self.combo_c_param.currentText()
        c_key = self.combo_c_param.currentData()

        if df.empty or x_key not in df.columns or y_key not in df.columns:
            self.ax_plot.text(0.5, 0.5, "Run Foci Detection to view\nnuclear parameter distributions",
                              ha="center", va="center", color="#607d8b", fontsize=11)
            self.ax_plot.axis("off")
            self.canvas_plot.draw()
            return

        x = pd.to_numeric(df[x_key], errors="coerce").values
        y = pd.to_numeric(df[y_key], errors="coerce").values
        valid = np.isfinite(x) & np.isfinite(y)
        df_valid = df.iloc[valid].copy()
        x = x[valid]
        y = y[valid]

        if len(x) == 0:
            self.canvas_plot.draw()
            return

        if c_key == "__IMAGE_GROUP__" and "Image" in df_valid.columns:
            palette = ["#1565c0", "#d32f2f", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f", "#ad1457", "#4e342e"]
            unique_imgs = list(dict.fromkeys(df_valid["Image"].tolist()))
            for idx_img, img_name in enumerate(unique_imgs):
                mask_img = (df_valid["Image"] == img_name).values
                short_name = img_name if len(img_name) <= 22 else img_name[:19] + "..."
                self.ax_plot.scatter(
                    x[mask_img], y[mask_img],
                    color=palette[idx_img % len(palette)],
                    label=f"{short_name} (n={int(mask_img.sum())})",
                    s=46, alpha=0.82, edgecolors="#263238", linewidths=0.5
                )
            self.ax_plot.legend(loc="best", fontsize=7.5, framealpha=0.88)
        elif c_key and c_key in df_valid.columns:
            c_vals = pd.to_numeric(df_valid[c_key], errors="coerce").values
            sc = self.ax_plot.scatter(x, y, c=c_vals, cmap="viridis", s=46, alpha=0.88, edgecolors="#263238", linewidths=0.6)
            if c_key == "Nuclear Health Index (%)":
                sc.set_clim(40.0, 100.0)
            cbar = self.fig_plot.colorbar(sc, ax=self.ax_plot, pad=0.02)
            cbar.set_label(c_label, fontsize=8.5)
            cbar.ax.tick_params(labelsize=8)
        else:
            self.ax_plot.scatter(x, y, color="#1565c0", s=46, alpha=0.85, edgecolors="#0d47a1", linewidths=0.6)

        if self.combo_plot_scope.currentIndex() == 0 and self.selected_nucleus_id is not None:
            sel_sub = df_valid[df_valid["Nucleus ID"] == self.selected_nucleus_id]
            if not sel_sub.empty:
                sx = float(sel_sub.iloc[0][x_key])
                sy = float(sel_sub.iloc[0][y_key])
                self.ax_plot.scatter([sx], [sy], s=140, facecolors="none", edgecolors="#d50000", linewidths=2.2, zorder=6)

        if self.chk_show_reg.isChecked() and len(x) >= 3 and np.std(x) > 0 and np.std(y) > 0:
            slope, intercept, r_val, p_val, _ = stats.linregress(x, y)
            x_line = np.linspace(x.min(), x.max(), 100)
            self.ax_plot.plot(x_line, slope * x_line + intercept, color="#d32f2f", linestyle="--", linewidth=1.5)
            title_extra = f"\nPearson r = {r_val:.3f} (p = {p_val:.3g}, n = {len(x)} nuclei)"
        else:
            title_extra = f" (n = {len(x)} nuclei)"

        # Apply user-defined X and Y axis range limits if provided
        if x_min_user is not None or x_max_user is not None:
            cur_xmin, cur_xmax = self.ax_plot.get_xlim()
            lo = x_min_user if x_min_user is not None else cur_xmin
            hi = x_max_user if x_max_user is not None else cur_xmax
            if lo < hi:
                self.ax_plot.set_xlim(lo, hi)

        if y_min_user is not None or y_max_user is not None:
            cur_ymin, cur_ymax = self.ax_plot.get_ylim()
            lo = y_min_user if y_min_user is not None else cur_ymin
            hi = y_max_user if y_max_user is not None else cur_ymax
            if lo < hi:
                self.ax_plot.set_ylim(lo, hi)

        self.ax_plot.set_xlabel(x_label, fontsize=9.5, fontweight="bold", color="#1f4e78")
        self.ax_plot.set_ylabel(y_label, fontsize=9.5, fontweight="bold", color="#1f4e78")
        self.ax_plot.set_title(f"{y_label} vs. {x_label}{title_extra}", fontsize=9.5, fontweight="bold", color="#263238")
        self.ax_plot.grid(True, linestyle=":", alpha=0.5)
        self.ax_plot.tick_params(labelsize=8.5)
        self.fig_plot.tight_layout()
        self.canvas_plot.draw()

    # -------------------------------------------------------------------------
    # EXCEL (.XLSX) & MULTI-PAGE PDF (.PDF) EXPORT
    # -------------------------------------------------------------------------
    def collect_all_cached_rows(self):
        all_rows = []
        ref_area = None
        ref_mean_int = None
        for rec in self.main_win.records:
            cached = self.cache.get(rec.name)
            if cached and cached["rows"]:
                if ref_area is None:
                    ref_area = float(np.median([r["Area (px)"] for r in cached["rows"]])) or 1.0
                    ref_mean_int = float(np.median([r["Nucleus Mean Intensity"] for r in cached["rows"]])) or 1.0
                for r in cached["rows"]:
                    row_copy = dict(r)
                    s_shape = 0.5 * (row_copy["Circularity Index"] + row_copy["Solidity"])
                    s_size = float(np.exp(-abs(row_copy["Area (px)"] - ref_area) / ref_area))
                    s_chrom = float(np.exp(-abs(row_copy["Nucleus Mean Intensity"] - ref_mean_int) / ref_mean_int))
                    nhs = 100.0 * (0.4 * s_shape + 0.3 * s_size + 0.3 * s_chrom)
                    row_copy["Nuclear Health Index (%)"] = round(float(np.clip(nhs, 0.0, 100.0)), 2)
                    all_rows.append(row_copy)
        return all_rows

    def build_summary_dataframe(self, df_nuclei):
        pos_col = [c for c in df_nuclei.columns if c.startswith("Positive Cell")]
        pos_col_name = pos_col[0] if pos_col else None

        summary_rows = []
        for img_name, grp in df_nuclei.groupby("Image", sort=False):
            n_nuc = len(grp)
            n_pos = int((grp[pos_col_name] == "YES").sum()) if pos_col_name else 0
            perc_pos = (n_pos / n_nuc * 100.0) if n_nuc > 0 else 0.0
            n_foci_pos = int((grp["Cell Phenotype"] == "Foci-positive").sum()) if "Cell Phenotype" in grp.columns else 0
            n_pan_nuc = int((grp["Cell Phenotype"] == "Pan-nuclear / Diffuse").sum()) if "Cell Phenotype" in grp.columns else 0
            n_mixed = int((grp["Cell Phenotype"] == "Mixed (Diffuse + Foci)").sum()) if "Cell Phenotype" in grp.columns else 0
            n_neg = int((grp["Cell Phenotype"] == "Negative").sum()) if "Cell Phenotype" in grp.columns else 0
            n_border = int((grp["Cell Phenotype"] == "Low / Borderline").sum()) if "Cell Phenotype" in grp.columns else 0

            summary_rows.append({
                "Image": img_name,
                "Total Nuclei Analyzed": n_nuc,
                "Foci-positive Count": n_foci_pos,
                "Foci-positive %": round((n_foci_pos / n_nuc * 100.0) if n_nuc > 0 else 0.0, 2),
                "Pan-nuclear / Diffuse Count": n_pan_nuc,
                "Pan-nuclear / Diffuse %": round((n_pan_nuc / n_nuc * 100.0) if n_nuc > 0 else 0.0, 2),
                "Mixed (Diffuse + Foci) Count": n_mixed,
                "Mixed (Diffuse + Foci) %": round((n_mixed / n_nuc * 100.0) if n_nuc > 0 else 0.0, 2),
                "Negative Count": n_neg,
                "Negative %": round((n_neg / n_nuc * 100.0) if n_nuc > 0 else 0.0, 2),
                "Low / Borderline Count": n_border,
                "Positive Nuclei Count": n_pos,
                "Positive Nuclei %": round(perc_pos, 2),
                "Mean Nucleus Area (px)": round(grp["Area (px)"].mean(), 1),
                "SD Nucleus Area (px)": round(grp["Area (px)"].std(ddof=1), 1) if n_nuc > 1 else 0.0,
                "Mean Circularity Index": round(grp["Circularity Index"].mean(), 4),
                "Mean Solidity": round(grp["Solidity"].mean(), 4),
                "Mean Nucleus IntDen": round(grp["Nucleus IntDen"].mean(), 1),
                "Mean Nuclear Health Index (%)": round(grp["Nuclear Health Index (%)"].mean(), 2),
                "Mean Green Foci / Nucleus": round(grp["Foci Green"].mean(), 2),
                "Median Green Foci / Nucleus": round(grp["Foci Green"].median(), 2),
                "Mean Red Foci / Nucleus": round(grp["Foci Red"].mean(), 2),
                "Median Red Foci / Nucleus": round(grp["Foci Red"].median(), 2),
                "Mean Colocalized Foci / Nucleus": round(grp["Colocalized Foci"].mean(), 2),
                "Median Colocalized Foci / Nucleus": round(grp["Colocalized Foci"].median(), 2),
                "Mean % Coloc (of Green)": round(grp["% Coloc (of Green)"].mean(), 2),
                "Mean % Coloc (of Red)": round(grp["% Coloc (of Red)"].mean(), 2),
                "Mean Green Focus Area (px)": round(grp["Mean Green Focus Area (px)"].mean(), 2),
                "Mean Red Focus Area (px)": round(grp["Mean Red Focus Area (px)"].mean(), 2),
            })
        return pd.DataFrame(summary_rows)

    def export_foci_excel(self):
        all_rows = self.collect_all_cached_rows()
        if not all_rows:
            QMessageBox.information(self, "No Data", "Run 'Detect Foci & Morphometry' first before exporting.")
            return

        df_nuclei = pd.DataFrame(all_rows)
        df_summary = self.build_summary_dataframe(df_nuclei)

        params_rows = [
            {"Parameter": "Nuclei Channel", "Value": self.combo_nuc_ch.currentText()},
            {"Parameter": "Foci Channel 1 (Green)", "Value": self.combo_green_ch.currentText()},
            {"Parameter": "Foci Channel 2 (Red)", "Value": self.combo_red_ch.currentText()},
            {"Parameter": "Typical Focus Radius (px)", "Value": self.spin_focus_rad.value()},
            {"Parameter": "Green Prominence (SNR x Noise)", "Value": self.spin_green_snr.value()},
            {"Parameter": "Red Prominence (SNR x Noise)", "Value": self.spin_red_snr.value()},
            {"Parameter": "Min Raw Peak Int (Green / Red)", "Value": f"{self.spin_g_min_int.value()} / {self.spin_r_min_int.value()}"},
            {"Parameter": "Focus Area Filter px (Min / Max)", "Value": f"{self.spin_min_focus_area.value()} / {self.spin_max_focus_area.value()}"},
            {"Parameter": "Max Colocalization Distance (px)", "Value": self.spin_coloc_dist.value()},
            {"Parameter": "Positive Cell Foci Cutoff", "Value": f">= {self.spin_pos_cutoff.value()} foci"},
            {"Parameter": "Exclude Border Nuclei", "Value": "YES" if self.chk_exclude_borders.isChecked() else "NO"},
        ]
        df_params = pd.DataFrame(params_rows)

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Single-Nucleus Foci Excel", "DLFQ_Nuclear_Foci_Results.xlsx", "Excel (*.xlsx)"
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".xlsx"):
            out_path += ".xlsx"

        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df_summary.to_excel(writer, index=False, sheet_name="Summary_Stats")
            df_nuclei.to_excel(writer, index=False, sheet_name="Single_Nuclei_Data")
            df_params.to_excel(writer, index=False, sheet_name="Analysis_Parameters")

            header_font = Font(color="FFFFFF", bold=True, size=11)
            fills = {
                "Summary_Stats": PatternFill(start_color="4A148C", end_color="4A148C", fill_type="solid"),
                "Single_Nuclei_Data": PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid"),
                "Analysis_Parameters": PatternFill(start_color="00695C", end_color="00695C", fill_type="solid"),
            }
            for s_name, fill in fills.items():
                ws = writer.sheets[s_name]
                for col_idx, col in enumerate(ws.columns, start=1):
                    cell_h = ws.cell(row=1, column=col_idx)
                    cell_h.fill = fill
                    cell_h.font = header_font
                    cell_h.alignment = Alignment(horizontal="center", vertical="center")
                    max_len = max(len(str(c.value or "")) for c in col)
                    ws.column_dimensions[cell_h.column_letter].width = min(max_len + 5, 45)
                    for c in col[1:]:
                        c.alignment = Alignment(horizontal="center")

        self.main_win.lbl_status.setText(f"Exported Foci Excel to {Path(out_path).name}")
        QMessageBox.information(
            self, "Excel Export Complete",
            f"Single-nucleus foci & morphometry workbook saved to:\n{out_path}\n\n"
            "Sheets included:\n1. Summary_Stats\n2. Single_Nuclei_Data\n3. Analysis_Parameters"
        )

    def _draw_scatter_spec_on_axes(self, fig, ax, df_all, x_key, x_label, y_key, y_label, c_key, c_label, title_override=None, cmap="viridis"):
        df_sub = df_all.copy()
        xv = pd.to_numeric(df_sub[x_key], errors="coerce").values
        yv = pd.to_numeric(df_sub[y_key], errors="coerce").values
        mask_v = np.isfinite(xv) & np.isfinite(yv)
        df_sub = df_sub.iloc[mask_v]
        xv, yv = xv[mask_v], yv[mask_v]
        base_title = title_override if title_override else f"{y_label} vs. {x_label}"
        if len(xv) > 0:
            if c_key == "__IMAGE_GROUP__" and "Image" in df_sub.columns:
                palette = ["#1565c0", "#d32f2f", "#2e7d32", "#ef6c00", "#6a1b9a", "#00838f", "#ad1457", "#4e342e"]
                unique_imgs = list(dict.fromkeys(df_sub["Image"].tolist()))
                for idx_img, img_name in enumerate(unique_imgs):
                    m_img = (df_sub["Image"] == img_name).values
                    short_n = img_name if len(img_name) <= 18 else img_name[:15] + "..."
                    ax.scatter(xv[m_img], yv[m_img], color=palette[idx_img % len(palette)],
                               label=f"{short_n} (n={int(m_img.sum())})", s=32, alpha=0.85, edgecolors="#263238", linewidths=0.4)
                ax.legend(loc="best", fontsize=7, framealpha=0.85)
            elif c_key and c_key in df_sub.columns:
                cv_arr = pd.to_numeric(df_sub[c_key], errors="coerce").values
                sc = ax.scatter(xv, yv, c=cv_arr, cmap=cmap, s=32, alpha=0.88, edgecolors="#263238", linewidths=0.4)
                if c_key == "Nuclear Health Index (%)":
                    sc.set_clim(40.0, 100.0)
                cb = fig.colorbar(sc, ax=ax, pad=0.02)
                cb.set_label(c_label or c_key, fontsize=7.5)
                cb.ax.tick_params(labelsize=7)
            else:
                ax.scatter(xv, yv, color="#1565c0", s=32, alpha=0.85)

            if len(xv) >= 3 and np.std(xv) > 0 and np.std(yv) > 0:
                sl, ic, rv, pv, _ = stats.linregress(xv, yv)
                xl = np.linspace(xv.min(), xv.max(), 100)
                ax.plot(xl, sl * xl + ic, color="#d32f2f", linestyle="--", linewidth=1.2)
                ax.set_title(f"{base_title}\n(r={rv:.3f}, p={pv:.3g}, n={len(xv)})", fontsize=9, fontweight="bold")
            else:
                ax.set_title(f"{base_title} (n={len(xv)})", fontsize=9, fontweight="bold")
        else:
            ax.set_title(base_title, fontsize=9, fontweight="bold")
        ax.set_xlabel(x_label, fontsize=8.5, fontweight="bold")
        ax.set_ylabel(y_label, fontsize=8.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.tick_params(labelsize=8)

    def export_foci_pdf(self):
        all_rows = self.collect_all_cached_rows()
        if not all_rows:
            QMessageBox.information(self, "No Data", "Run 'Detect Foci & Morphometry' first before exporting PDF.")
            return

        x_label = self.combo_x_param.currentText()
        x_key = self.combo_x_param.currentData()
        y_label = self.combo_y_param.currentText()
        y_key = self.combo_y_param.currentData()
        c_label = self.combo_c_param.currentText()
        c_key = self.combo_c_param.currentData()
        is_curr_hist = (self.combo_plot_type.currentIndex() == 1)

        sel_dlg = PdfChartSelectionDialog(self, x_label, y_label, c_label, is_curr_hist)
        if sel_dlg.exec_() != QDialog.Accepted:
            return
        opts = sel_dlg.get_selected_options()

        if not (opts["include_image"] or opts["include_active_plot"] or opts["include_table"] or opts["charts"]):
            QMessageBox.warning(self, "Nothing Selected", "Please select at least one image, table, or chart to export.")
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Nuclear Foci & Scatter PDF Report", "DLFQ_Nuclear_Foci_Report.pdf", "PDF (*.pdf)"
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".pdf"):
            out_path += ".pdf"

        df_all = pd.DataFrame(all_rows)
        df_sum = self.build_summary_dataframe(df_all)
        pages_saved = 0

        with PdfPages(out_path) as pdf:
            # PAGE 1 (only if at least one Page 1 section is selected)
            has_p1 = opts["include_image"] or opts["include_active_plot"] or opts["include_table"]
            if has_p1:
                fig1 = Figure(figsize=(11.69, 8.27))
                fig1.suptitle(
                    "DLFluoresenceQuantifier — Single-Nucleus DNA Damage Foci & Morphometry Report",
                    fontsize=14, fontweight="bold", color="#1f4e78", y=0.97
                )

                top_y = 0.36 if opts["include_table"] else 0.10
                top_h = 0.54 if opts["include_table"] else 0.80

                if opts["include_image"]:
                    im_rect = [0.04, top_y, 0.44, top_h] if opts["include_active_plot"] else [0.15, top_y, 0.70, top_h]
                    ax_im = fig1.add_axes(im_rect)
                    rec = self.main_win.records[self.main_win.current_idx]
                    comp = self.main_win.build_rgb_array(rec, True, True, True)
                    ax_im.imshow(comp)
                    ax_im.axis("off")
                    ax_im.set_title(f"Segmented Nuclei & Foci: {rec.name}", fontsize=10, fontweight="bold")
                    cached = self.cache.get(rec.name)
                    if cached:
                        labels = cached["labels"]
                        ov = cached["overlay"]
                        for nid in range(1, labels.max() + 1):
                            n_bin = (labels == nid).astype(np.uint8)
                            if n_bin.sum() == 0:
                                continue
                            contours, _ = cv2.findContours(n_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            for cnt in contours:
                                cnt = cnt.squeeze()
                                if cnt.ndim == 2:
                                    ax_im.plot(cnt[:, 0], cnt[:, 1], color="#00e5ff", linewidth=1.0)
                        if ov["green_only"]:
                            pts = np.array(ov["green_only"])
                            ax_im.scatter(pts[:, 0], pts[:, 1], s=20, facecolors="none", edgecolors="#ffffff", linewidths=1.1, label="Green-Ch Foci")
                        if ov["red_only"]:
                            pts = np.array(ov["red_only"])
                            ax_im.scatter(pts[:, 0], pts[:, 1], s=20, facecolors="none", edgecolors="#006400", linewidths=1.3, label="Red-Ch Foci")
                        if ov["coloc"]:
                            pts = np.array(ov["coloc"])
                            ax_im.scatter(pts[:, 0], pts[:, 1], s=26, marker="D", facecolors="#ffea00", edgecolors="black", linewidths=0.6, label="Coloc (G+R)")
                        ax_im.legend(loc="lower right", fontsize=7.5, framealpha=0.75)

                if opts["include_active_plot"]:
                    sc_rect = [0.55, top_y + 0.04, 0.40, top_h - 0.06] if opts["include_image"] else [0.12, top_y + 0.04, 0.78, top_h - 0.06]
                    ax_sc = fig1.add_axes(sc_rect)
                    if is_curr_hist:
                        self._draw_histogram_on_axes(
                            ax_sc, df_all, x_label, x_key,
                            x_min_user=self._parse_axis_bound(self.edit_x_min.text()),
                            x_max_user=self._parse_axis_bound(self.edit_x_max.text()),
                            y_min_user=self._parse_axis_bound(self.edit_y_min.text()),
                            y_max_user=self._parse_axis_bound(self.edit_y_max.text())
                        )
                    else:
                        self._draw_scatter_spec_on_axes(fig1, ax_sc, df_all, x_key, x_label, y_key, y_label, c_key, c_label)

                if opts["include_table"]:
                    tbl_rect = [0.04, 0.04, 0.92, 0.27] if (opts["include_image"] or opts["include_active_plot"]) else [0.04, 0.12, 0.92, 0.76]
                    ax_tbl = fig1.add_axes(tbl_rect)
                    ax_tbl.axis("off")
                    cols_show = [
                        "Image", "Total Nuclei Analyzed", "Positive Nuclei %",
                        "Mean Nucleus Area (px)", "Mean Circularity Index",
                        "Mean Green Foci / Nucleus", "Mean Red Foci / Nucleus",
                        "Mean Colocalized Foci / Nucleus", "Mean % Coloc (of Green)"
                    ]
                    tbl_data = df_sum[cols_show].values.tolist()
                    tbl = ax_tbl.table(
                        cellText=tbl_data,
                        colLabels=[c.replace(" / Nucleus", "\n/ Nucleus") for c in cols_show],
                        loc="center",
                        cellLoc="center"
                    )
                    tbl.auto_set_font_size(False)
                    tbl.set_fontsize(7.5)
                    tbl.scale(1.0, 1.45)
                    for (r_i, c_i), cell in tbl.get_celld().items():
                        if r_i == 0:
                            cell.set_facecolor("#4a148c")
                            cell.get_text().set_color("white")
                            cell.get_text().set_weight("bold")

                pdf.savefig(fig1)
                pages_saved += 1

            # EXTRA PAGES: SELECTED MULTIPARAMETRIC CHARTS (UP TO 4 PER PAGE)
            selected_charts = opts["charts"]
            positions = [
                [0.07, 0.54, 0.39, 0.34],
                [0.56, 0.54, 0.39, 0.34],
                [0.07, 0.09, 0.39, 0.34],
                [0.56, 0.09, 0.39, 0.34],
            ]
            for page_start in range(0, len(selected_charts), 4):
                chunk = selected_charts[page_start:page_start + 4]
                fig_c = Figure(figsize=(11.69, 8.27))
                fig_c.suptitle(
                    "Single-Nucleus Parameter Distributions & Multi-Dimensional Correlations",
                    fontsize=13, fontweight="bold", color="#1f4e78", y=0.96
                )
                for (ctype, xk, yk, ck, ptitle), rect in zip(chunk, positions):
                    axp = fig_c.add_axes(rect)
                    if ctype == "Histogram":
                        self._draw_histogram_on_axes(axp, df_all, xk, xk)
                        axp.set_title(ptitle, fontsize=9, fontweight="bold")
                    else:
                        self._draw_scatter_spec_on_axes(fig_c, axp, df_all, xk, xk, yk, yk, ck, ck, title_override=ptitle, cmap="plasma")

                pdf.savefig(fig_c)
                pages_saved += 1

        self.main_win.lbl_status.setText(f"Exported {pages_saved}-page PDF report to {Path(out_path).name}")
        QMessageBox.information(
            self, "PDF Report Complete",
            f"Custom PDF report ({pages_saved} page{'s' if pages_saved != 1 else ''}) saved to:\n{out_path}"
        )



# =============================================================================
# 1) GLOBAL MOUSE-WHEEL GUARD FOR TOOLBAR SPINBOXES, SLIDERS & COMBOBOXES
# =============================================================================
class NoWheelEventFilter(QObject):
    """Prevents accidental value changes when scrolling the left toolbar with the mouse wheel."""
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel:
            if isinstance(obj, (QSpinBox, QDoubleSpinBox, QComboBox, QSlider)):
                event.ignore()
                return True
        return super().eventFilter(obj, event)


def convert_channel_to_8bit(arr, mode="scale_minmax"):
    """Converts a single 2D microscopy channel to uint8 (8-bit) like ImageJ/Fiji."""
    if arr.dtype == np.uint8:
        return arr.copy()
    arr_f = arr.astype(np.float32)
    if mode == "scale_minmax":
        mn, mx = float(arr_f.min()), float(arr_f.max())
        if mx <= mn:
            return np.zeros(arr.shape, dtype=np.uint8)
        return np.clip((arr_f - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)
    elif mode == "scale_bitdepth":
        max_possible = 4095.0 if arr.max() <= 4095 else 65535.0
        return np.clip((arr_f / max_possible) * 255.0, 0, 255).astype(np.uint8)
    else:  # percentile 0.35% - 99.65% (Fiji Auto Contrast style)
        p_low, p_high = np.percentile(arr_f, (0.35, 99.65))
        if p_high <= p_low:
            return np.zeros(arr.shape, dtype=np.uint8)
        return np.clip((arr_f - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)


def get_bit_depth_label(arr):
    """Returns a human-readable bit-depth string for a channel array."""
    if arr.dtype == np.uint8:
        return "8-bit (uint8)"
    elif arr.dtype == np.uint16:
        if arr.max() <= 4095:
            return "12-bit (in uint16)"
        return "16-bit (uint16)"
    elif arr.dtype in (np.float32, np.float64):
        return f"Float ({arr.dtype})"
    return str(arr.dtype)


class ImageRecord:
    """Stores image data, channel arrays, masks, manual count, and undo history for a single field."""
    def __init__(self, filepath, name, channels, brightfield=None):
        self.filepath = filepath
        self.name = name
        self.channels = channels
        self.brightfield = brightfield
        self.shape = channels[0].shape
        self.roi_masks = []
        self.excl_mask = np.zeros(self.shape, dtype=bool)
        self.nuc_train_masks = []
        self.bg_train_masks = []
        self.nuclei_mask = None
        self.manual_nuclei_count = 0
        self.selected = True
        self.history = []

    def push_history(self):
        """Saves a deep snapshot of current masks and manual count for Undo support."""
        snapshot = {
            "roi_masks": [(n, m.copy()) for n, m in self.roi_masks],
            "excl_mask": self.excl_mask.copy(),
            "nuc_train_masks": [m.copy() for m in self.nuc_train_masks],
            "bg_train_masks": [m.copy() for m in self.bg_train_masks],
            "nuclei_mask": self.nuclei_mask.copy() if self.nuclei_mask is not None else None,
            "manual_nuclei_count": self.manual_nuclei_count,
        }
        self.history.append(snapshot)
        if len(self.history) > 20:
            self.history.pop(0)

    def pop_history(self):
        """Restores the previous mask state."""
        if not self.history:
            return False
        snapshot = self.history.pop()
        self.roi_masks = snapshot["roi_masks"]
        self.excl_mask = snapshot["excl_mask"]
        self.nuc_train_masks = snapshot["nuc_train_masks"]
        self.bg_train_masks = snapshot["bg_train_masks"]
        self.nuclei_mask = snapshot["nuclei_mask"]
        self.manual_nuclei_count = snapshot.get("manual_nuclei_count", 0)
        return True


class DLFluoresenceQuantifier(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DLFluoresenceQuantifier v1.0.7")
        self.resize(1560, 930)

        self.records = []
        self.current_idx = -1

        self.active_selector = None
        self.draw_mode = None

        self.trained_nuclei_clf = None
        self.drag_nuc_target = None
        self.drag_nuc_last_xy = None
        self.drag_nuc_orig_mask = None
        self.drag_nuc_offset = [0, 0]

        self.xlim = None
        self.ylim = None
        self.pan_start = None

        self.init_ui()

        # Keyboard shortcut Ctrl+Z for Undo
        self.shortcut_undo = QShortcut(QKeySequence("Ctrl+Z"), self)
        self.shortcut_undo.activated.connect(self.undo_last_action)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # =====================================================================
        # COLUMN 1 (LEFT): BALANCED 11.5px FONT + FULL-FIT TOOLBAR (650px)
        # =====================================================================
        self.scroll_left = QScrollArea()
        self.scroll_left.setWidgetResizable(True)
        self.scroll_left.setMinimumWidth(565)
        self.scroll_left.setMaximumWidth(665)
        self.scroll_left.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        main_layout.addWidget(self.scroll_left)

        self.btn_toggle_sidebar = QPushButton("◀")
        self.btn_toggle_sidebar.setFixedWidth(18)
        self.btn_toggle_sidebar.setToolTip("Mostra / Nascondi barra strumenti sinistra")
        self.btn_toggle_sidebar.setStyleSheet("""
            QPushButton {
                background-color: #2D2D30;
                color: #90CAF9;
                font-weight: bold;
                border: 1px solid #454545;
                border-radius: 3px;
                padding: 0px;
            }
            QPushButton:hover {
                background-color: #3E3E42;
            }
        """)
        self.btn_toggle_sidebar.clicked.connect(self.toggle_left_sidebar)
        main_layout.addWidget(self.btn_toggle_sidebar)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(6, 6, 10, 6)
        left_layout.setSpacing(8)
        self.scroll_left.setWidget(left_panel)

        left_panel.setStyleSheet("""
            QWidget {
                font-size: 11.5px;
            }
            QGroupBox {
                font-size: 11.5px;
                font-weight: bold;
                border: 1px solid #b0bec5;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
            QPushButton {
                font-size: 11.5px;
                text-align: left;
                padding: 4px 8px;
                min-height: 22px;
            }
            QLabel, QCheckBox, QSpinBox, QComboBox {
                font-size: 11.5px;
            }
        """)

        # 0. Project, Guide & History Controls
        grp_proj = QGroupBox("0. Welcome Screen, User Guide, Project && History")
        proj_layout = QVBoxLayout()
        proj_layout.setSpacing(5)

        row_guides = QHBoxLayout()
        btn_welcome = QPushButton("Welcome / Credits Screen")
        btn_welcome.setStyleSheet("background-color: #0d47a1; color: white; font-weight: bold;")
        btn_welcome.clicked.connect(self.open_welcome_screen)

        btn_user_guide = QPushButton("User Guide && Manual")
        btn_user_guide.setStyleSheet("background-color: #1565c0; color: white; font-weight: bold;")
        btn_user_guide.clicked.connect(self.open_user_guide)
        row_guides.addWidget(btn_welcome)
        row_guides.addWidget(btn_user_guide)
        proj_layout.addLayout(row_guides)

        row_proj_files = QHBoxLayout()
        btn_save_proj = QPushButton("Save Project (.cfq)")
        btn_save_proj.setStyleSheet("background-color: #37474f; color: white; font-weight: bold;")
        btn_save_proj.clicked.connect(self.save_project)

        btn_load_proj = QPushButton("Load Project (.cfq)")
        btn_load_proj.setStyleSheet("background-color: #455a64; color: white; font-weight: bold;")
        btn_load_proj.clicked.connect(self.load_project)

        row_proj_files.addWidget(btn_save_proj)
        row_proj_files.addWidget(btn_load_proj)
        proj_layout.addLayout(row_proj_files)

        row_proj_actions = QHBoxLayout()
        self.btn_undo = QPushButton("Undo Last Action (Ctrl+Z)")
        self.btn_undo.setStyleSheet("background-color: #f57c00; color: white; font-weight: bold;")
        self.btn_undo.clicked.connect(self.undo_last_action)

        btn_close_proj = QPushButton("Close Project")
        btn_close_proj.setStyleSheet("background-color: #c62828; color: white; font-weight: bold;")
        btn_close_proj.clicked.connect(self.close_project)

        row_proj_actions.addWidget(self.btn_undo, stretch=3)
        row_proj_actions.addWidget(btn_close_proj, stretch=2)
        proj_layout.addLayout(row_proj_actions)

        grp_proj.setLayout(proj_layout)
        left_layout.addWidget(grp_proj)

        # 1. Image Loading
        grp_load = QGroupBox("1. Load Images")
        load_layout = QVBoxLayout()
        load_layout.setSpacing(5)

        btn_load = QPushButton("1A. Load Multichannel / LIF Images")
        btn_load.setStyleSheet("font-weight: bold; background-color: #2b5b84; color: white;")
        btn_load.clicked.connect(self.load_images)
        load_layout.addWidget(btn_load)

        btn_merge = QPushButton("1B. Merge Separate Files (Tubulin + DAPI / BF)")
        btn_merge.setStyleSheet("font-weight: bold; background-color: #00695c; color: white;")
        btn_merge.clicked.connect(self.load_and_merge_channels)
        load_layout.addWidget(btn_merge)

        grp_load.setLayout(load_layout)
        left_layout.addWidget(grp_load)

        # 2. Analysis ROIs
        grp_roi = QGroupBox("2. Fluorescence Analysis ROIs (Yellow)")
        roi_layout = QVBoxLayout()
        roi_layout.setSpacing(5)
        btn_roi_circle = QPushButton("Draw Circle / Ellipse ROI")
        btn_roi_circle.clicked.connect(lambda: self.activate_tool("roi_circle"))
        btn_roi_free = QPushButton("Draw Freehand Polygon ROI")
        btn_roi_free.clicked.connect(lambda: self.activate_tool("roi_free"))
        btn_roi_clear = QPushButton("Clear Analysis ROIs")
        btn_roi_clear.clicked.connect(self.clear_rois)
        roi_layout.addWidget(btn_roi_circle)
        roi_layout.addWidget(btn_roi_free)
        roi_layout.addWidget(btn_roi_clear)
        grp_roi.setLayout(roi_layout)
        left_layout.addWidget(grp_roi)

        # 3. Debris Exclusion
        grp_excl = QGroupBox("3. Exclude Artifacts / Debris (Red)")
        excl_layout = QVBoxLayout()
        excl_layout.setSpacing(5)
        btn_excl_circle = QPushButton("Exclude Circle Area")
        btn_excl_circle.clicked.connect(lambda: self.activate_tool("excl_circle"))
        btn_excl_free = QPushButton("Exclude Freehand Area")
        btn_excl_free.clicked.connect(lambda: self.activate_tool("excl_free"))
        btn_excl_clear = QPushButton("Clear Exclusions")
        btn_excl_clear.clicked.connect(self.clear_exclusions)
        excl_layout.addWidget(btn_excl_circle)
        excl_layout.addWidget(btn_excl_free)
        excl_layout.addWidget(btn_excl_clear)
        grp_excl.setLayout(excl_layout)
        left_layout.addWidget(grp_excl)

        # 4. Nuclei Detection, Manual Tracing, Size Limit, Circularity & Template Memory
        grp_nuc = QGroupBox("4. Nuclei Count, Manual Tracing && Morpho-Template AI")
        nuc_layout = QVBoxLayout()
        nuc_layout.setSpacing(5)

        row_manual_cnt = QHBoxLayout()
        lbl_man_cnt = QLabel("Manual Nuclei Count (0 = Auto):")
        lbl_man_cnt.setStyleSheet("font-weight: bold; color: #4DD0E1;")
        self.spin_manual_nuc = QSpinBox()
        self.spin_manual_nuc.setRange(0, 9999)
        self.spin_manual_nuc.setValue(0)
        self.spin_manual_nuc.setToolTip("Type the exact number of nuclei for this image (leave 0 to use traced/detected nuclei).")
        self.spin_manual_nuc.valueChanged.connect(self.on_manual_nuclei_count_changed)
        row_manual_cnt.addWidget(lbl_man_cnt)
        row_manual_cnt.addWidget(self.spin_manual_nuc)
        nuc_layout.addLayout(row_manual_cnt)

        row_man_draw = QHBoxLayout()
        btn_man_nuc_circle = QPushButton("Draw Manual Nucleus (Circle)")
        btn_man_nuc_circle.setStyleSheet("background-color: #00838f; color: white; font-weight: bold;")
        btn_man_nuc_circle.clicked.connect(lambda: self.activate_tool("manual_nuc_circle"))

        btn_man_nuc_free = QPushButton("Freehand")
        btn_man_nuc_free.setStyleSheet("background-color: #0097a7; color: white; font-weight: bold;")
        btn_man_nuc_free.clicked.connect(lambda: self.activate_tool("manual_nuc_free"))
        row_man_draw.addWidget(btn_man_nuc_circle, stretch=3)
        row_man_draw.addWidget(btn_man_nuc_free, stretch=1)
        nuc_layout.addLayout(row_man_draw)

        btn_clear_nuclei = QPushButton("Clear All Nuclei Masks && Reset Manual Count")
        btn_clear_nuclei.clicked.connect(self.clear_nuclei_masks)
        nuc_layout.addWidget(btn_clear_nuclei)

        # --- Automatic AI + Watershed + Template Memory Section ---
        row_bf = QHBoxLayout()
        row_bf.addWidget(QLabel("Auto Nuclei Channel (1=R, 2=G, 3=B):"))
        self.spin_bf_ch = QSpinBox()
        self.spin_bf_ch.setRange(1, 10)
        self.spin_bf_ch.setValue(3)
        row_bf.addWidget(self.spin_bf_ch)
        nuc_layout.addLayout(row_bf)

        lbl_instruct = QLabel(
            "Or for Auto AI: draw 2-4 circles inside sample nuclei (memorizes texture & shape templates):"
        )
        lbl_instruct.setWordWrap(True)
        lbl_instruct.setStyleSheet("font-weight: normal; color: #B0BEC5;")
        nuc_layout.addWidget(lbl_instruct)

        row_train_nuc = QHBoxLayout()
        btn_ex_nuc_circle = QPushButton("+ AI Sample Nucleus (Circle)")
        btn_ex_nuc_circle.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold;")
        btn_ex_nuc_circle.clicked.connect(lambda: self.activate_tool("train_nuc_circle"))

        btn_ex_nuc_free = QPushButton("+ Freehand")
        btn_ex_nuc_free.setStyleSheet("background-color: #388e3c; color: white;")
        btn_ex_nuc_free.clicked.connect(lambda: self.activate_tool("train_nuc_free"))
        row_train_nuc.addWidget(btn_ex_nuc_circle, stretch=3)
        row_train_nuc.addWidget(btn_ex_nuc_free, stretch=1)
        nuc_layout.addLayout(row_train_nuc)

        btn_ex_bg = QPushButton("+ AI Background / Cytoplasm Sample (for BF)")
        btn_ex_bg.setStyleSheet("background-color: #ef6c00; color: white;")
        btn_ex_bg.clicked.connect(lambda: self.activate_tool("train_bg_circle"))
        nuc_layout.addWidget(btn_ex_bg)

        btn_clear_train = QPushButton("Clear AI Training Samples")
        btn_clear_train.clicked.connect(self.clear_training_examples)
        nuc_layout.addWidget(btn_clear_train)

        row_prob = QHBoxLayout()
        row_prob.addWidget(QLabel("Tighten Borders (Probability %):"))
        self.spin_nuc_prob = QSpinBox()
        self.spin_nuc_prob.setRange(30, 95)
        self.spin_nuc_prob.setValue(65)
        row_prob.addWidget(self.spin_nuc_prob)
        nuc_layout.addLayout(row_prob)

        row_min_area = QHBoxLayout()
        lbl_min_area = QLabel("Min Nucleus Area (px):")
        lbl_min_area.setStyleSheet("font-weight: bold; color: #81C784;")
        self.spin_min_nuc_area = QSpinBox()
        self.spin_min_nuc_area.setRange(10, 50000)
        self.spin_min_nuc_area.setSingleStep(25)
        self.spin_min_nuc_area.setValue(150)
        row_min_area.addWidget(lbl_min_area)
        row_min_area.addWidget(self.spin_min_nuc_area)
        nuc_layout.addLayout(row_min_area)

        row_circ = QHBoxLayout()
        lbl_circ = QLabel("Min Circularity % (0=Off, BF~45):")
        lbl_circ.setStyleSheet("font-weight: bold; color: #CE93D8;")
        self.spin_min_circ = QSpinBox()
        self.spin_min_circ.setRange(0, 95)
        self.spin_min_circ.setSingleStep(5)
        self.spin_min_circ.setValue(0)
        self.spin_min_circ.setToolTip("Filters out elongated cytoplasmic shadows/debris (100% = perfect circle; 40-55% ideal for Brightfield).")
        row_circ.addWidget(lbl_circ)
        row_circ.addWidget(self.spin_min_circ)
        nuc_layout.addLayout(row_circ)

        row_sep = QHBoxLayout()
        row_sep.addWidget(QLabel("Splitting Diameter (px):"))
        self.spin_sep_diam = QSpinBox()
        self.spin_sep_diam.setRange(6, 200)
        self.spin_sep_diam.setValue(25)
        row_sep.addWidget(self.spin_sep_diam)
        nuc_layout.addLayout(row_sep)

        self.chk_is_bf = QCheckBox("Brightfield Mode (dark nuclei on bright bg)")
        self.chk_is_bf.setChecked(False)
        nuc_layout.addWidget(self.chk_is_bf)

        self.btn_detect_nuc = QPushButton("Train && Split All Nuclei (Auto AI)")
        self.btn_detect_nuc.setStyleSheet("font-weight: bold; background-color: #0277bd; color: white; padding: 6px 8px;")
        self.btn_detect_nuc.clicked.connect(self.train_and_detect_nuclei)
        nuc_layout.addWidget(self.btn_detect_nuc)

        self.btn_apply_trained = QPushButton("Apply Trained Model to This Image")
        self.btn_apply_trained.setEnabled(False)
        self.btn_apply_trained.clicked.connect(self.apply_existing_model)
        nuc_layout.addWidget(self.btn_apply_trained)

        row_ai_io = QHBoxLayout()
        self.btn_save_ai = QPushButton("Save AI Model (.aim)")
        self.btn_save_ai.setEnabled(False)
        self.btn_save_ai.clicked.connect(self.save_ai_model)

        btn_load_ai = QPushButton("Load AI Model (.aim)")
        btn_load_ai.clicked.connect(self.load_ai_model)
        row_ai_io.addWidget(self.btn_save_ai)
        row_ai_io.addWidget(btn_load_ai)
        nuc_layout.addLayout(row_ai_io)

        self.chk_quant_inside_nuclei = QCheckBox("Quantify ONLY inside detected / traced nuclei")
        nuc_layout.addWidget(self.chk_quant_inside_nuclei)
        grp_nuc.setLayout(nuc_layout)
        left_layout.addWidget(grp_nuc)

        # 5. Independent Per-Channel Session Thresholds
        grp_quant = QGroupBox("5. Per-Channel Thresholds (0 = Auto Otsu)")
        q_layout = QVBoxLayout()
        q_layout.setSpacing(5)

        self.spin_ch_thresholds = []
        ch_thresh_specs = [
            ("Threshold Ch 1 (Red):", "#d32f2f"),
            ("Threshold Ch 2 (Green):", "#388e3c"),
            ("Threshold Ch 3 (Blue):", "#1976d2"),
        ]
        for idx_c, (lbl_txt, col_hex) in enumerate(ch_thresh_specs):
            row_c = QHBoxLayout()
            lbl_c = QLabel(lbl_txt)
            lbl_c.setStyleSheet(f"color: {col_hex}; font-weight: bold;")
            sp_c = QSpinBox()
            sp_c.setRange(0, 65535)
            sp_c.setValue(0)
            sp_c.valueChanged.connect(lambda val, c=idx_c: self.on_channel_thresh_spin_changed(c, val))
            row_c.addWidget(lbl_c)
            row_c.addWidget(sp_c)
            q_layout.addLayout(row_c)
            self.spin_ch_thresholds.append(sp_c)

        row_prev_ch = QHBoxLayout()
        row_prev_ch.addWidget(QLabel("Slider & Preview Channel:"))
        self.combo_thresh_ch = QComboBox()
        self.combo_thresh_ch.addItems(["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"])
        self.combo_thresh_ch.currentIndexChanged.connect(self.on_preview_channel_changed)
        row_prev_ch.addWidget(self.combo_thresh_ch)
        q_layout.addLayout(row_prev_ch)

        self.slider_thresh = QSlider(Qt.Horizontal)
        self.slider_thresh.setRange(0, 255)
        self.slider_thresh.setValue(0)
        self.slider_thresh.valueChanged.connect(self.on_slider_thresh_changed)
        q_layout.addWidget(self.slider_thresh)

        row_otsu_btns = QHBoxLayout()
        btn_otsu_curr = QPushButton("Otsu Preview Ch")
        btn_otsu_curr.clicked.connect(self.suggest_otsu_single_channel)

        btn_otsu_all = QPushButton("Otsu All 3 Channels")
        btn_otsu_all.setStyleSheet("font-weight: bold;")
        btn_otsu_all.clicked.connect(self.suggest_otsu_all_channels)

        row_otsu_btns.addWidget(btn_otsu_curr)
        row_otsu_btns.addWidget(btn_otsu_all)
        q_layout.addLayout(row_otsu_btns)

        self.chk_preview_thresh = QCheckBox("Show Selected Channel Preview (Magenta)")
        self.chk_preview_thresh.setStyleSheet("color: #F48FB1; font-weight: bold;")
        self.chk_preview_thresh.stateChanged.connect(self.update_display)
        q_layout.addWidget(self.chk_preview_thresh)

        grp_quant.setLayout(q_layout)
        left_layout.addWidget(grp_quant)

        # 6. Colocalization / Double Labeling
        grp_coloc = QGroupBox("6. Colocalization / Double Labeling")
        coloc_layout = QVBoxLayout()
        coloc_layout.setSpacing(5)

        self.chk_enable_coloc = QCheckBox("Enable Double-Labeling in Excel")
        self.chk_enable_coloc.setChecked(True)
        coloc_layout.addWidget(self.chk_enable_coloc)

        row_coloc_pair = QHBoxLayout()
        row_coloc_pair.addWidget(QLabel("Channel Pair:"))
        self.combo_coloc_pair = QComboBox()
        self.combo_coloc_pair.addItems([
            "Ch 1 (Red) + Ch 2 (Green)",
            "Ch 1 (Red) + Ch 3 (Blue)",
            "Ch 2 (Green) + Ch 3 (Blue)"
        ])
        self.combo_coloc_pair.currentIndexChanged.connect(self.update_display)
        row_coloc_pair.addWidget(self.combo_coloc_pair)
        coloc_layout.addLayout(row_coloc_pair)

        row_coloc_ta = QHBoxLayout()
        row_coloc_ta.addWidget(QLabel("Threshold Channel A:"))
        self.spin_coloc_ta = QSpinBox()
        self.spin_coloc_ta.setRange(0, 65535)
        self.spin_coloc_ta.setValue(0)
        self.spin_coloc_ta.valueChanged.connect(self.update_display)
        row_coloc_ta.addWidget(self.spin_coloc_ta)
        coloc_layout.addLayout(row_coloc_ta)

        row_coloc_tb = QHBoxLayout()
        row_coloc_tb.addWidget(QLabel("Threshold Channel B:"))
        self.spin_coloc_tb = QSpinBox()
        self.spin_coloc_tb.setRange(0, 65535)
        self.spin_coloc_tb.setValue(0)
        self.spin_coloc_tb.valueChanged.connect(self.update_display)
        row_coloc_tb.addWidget(self.spin_coloc_tb)
        coloc_layout.addLayout(row_coloc_tb)

        btn_coloc_otsu = QPushButton("Suggest Otsu Thresholds (Ch A && Ch B)")
        btn_coloc_otsu.clicked.connect(self.suggest_coloc_otsu)
        coloc_layout.addWidget(btn_coloc_otsu)

        self.chk_preview_coloc = QCheckBox("Show Double-Positive Preview (Cyan)")
        self.chk_preview_coloc.setStyleSheet("color: #4DD0E1; font-weight: bold;")
        self.chk_preview_coloc.stateChanged.connect(self.update_display)
        coloc_layout.addWidget(self.chk_preview_coloc)

        grp_coloc.setLayout(coloc_layout)
        left_layout.addWidget(grp_coloc)

        # 7. Excel Export
        grp_export = QGroupBox("7. Excel Export")
        exp_layout = QVBoxLayout()
        exp_layout.setSpacing(5)

        btn_quant_curr = QPushButton("Export Current Image to Excel (.xlsx)")
        btn_quant_curr.setStyleSheet("font-weight: bold; background-color: #2e7d32; color: white;")
        btn_quant_curr.clicked.connect(lambda: self.quantify(all_images=False))
        exp_layout.addWidget(btn_quant_curr)

        btn_quant_all = QPushButton("Export ALL Loaded Images to Excel (.xlsx)")
        btn_quant_all.setStyleSheet("font-weight: bold; background-color: #1b5e20; color: white;")
        btn_quant_all.clicked.connect(lambda: self.quantify(all_images=True))
        exp_layout.addWidget(btn_quant_all)

        grp_export.setLayout(exp_layout)
        left_layout.addWidget(grp_export)

        # 8. Batch Automation & Image Bit-Depth Panel (Fiji-style)
        grp_batch = QGroupBox("8. Batch Apply & Bit-Depth (Fiji-Style 8-bit)")
        batch_layout = QVBoxLayout()
        batch_layout.setSpacing(5)

        self.lbl_bit_depth = QLabel("Bit-Depth: No image loaded")
        self.lbl_bit_depth.setStyleSheet(
            "background-color: #1A237E; color: #E3F2FD; border: 1px solid #3949AB; "
            "padding: 5px; border-radius: 4px; font-weight: bold;"
        )
        self.lbl_bit_depth.setWordWrap(True)
        batch_layout.addWidget(self.lbl_bit_depth)

        row_8bit = QHBoxLayout()
        self.combo_8bit_mode = QComboBox()
        self.combo_8bit_mode.addItems([
            "Scale Min-Max (Fiji Default)",
            "Scale Full Bit-Depth (12/16->8)",
            "Auto Contrast (0.35% sat.)"
        ])
        row_8bit.addWidget(self.combo_8bit_mode, stretch=2)
        btn_conv_curr_8bit = QPushButton("Current -> 8-bit")
        btn_conv_curr_8bit.setStyleSheet("background-color: #00838f; color: white; font-weight: bold;")
        btn_conv_curr_8bit.clicked.connect(lambda: self.convert_images_to_8bit(all_images=False))
        row_8bit.addWidget(btn_conv_curr_8bit, stretch=1)
        batch_layout.addLayout(row_8bit)

        btn_conv_all_8bit = QPushButton("Convert ALL Open Images to 8-bit (like Fiji)")
        btn_conv_all_8bit.setStyleSheet("background-color: #006064; color: white; font-weight: bold;")
        btn_conv_all_8bit.clicked.connect(lambda: self.convert_images_to_8bit(all_images=True))
        batch_layout.addWidget(btn_conv_all_8bit)

        btn_apply_all_same = QPushButton("Apply Same Analysis to ALL Open Images")
        btn_apply_all_same.setStyleSheet("background-color: #6a1b9a; color: white; font-weight: bold; padding: 6px 8px;")
        btn_apply_all_same.setToolTip(
            "Applies current AI nuclei model (or fast Otsu if no model), active Tab 1 thresholds, "
            "and runs Tab 2 Foci & Morphometry identically on ALL loaded images."
        )
        btn_apply_all_same.clicked.connect(self.apply_analysis_to_all_images)
        batch_layout.addWidget(btn_apply_all_same)

        grp_batch.setLayout(batch_layout)
        left_layout.addWidget(grp_batch)

        self.lbl_saturation = QLabel("")
        self.lbl_saturation.setStyleSheet("color: #d32f2f; font-weight: bold;")
        self.lbl_saturation.setWordWrap(True)
        left_layout.addWidget(self.lbl_saturation)

        self.lbl_status = QLabel("Ready. Wheel = Zoom | Drag = Pan Field or Move Nucleus Circle | Ctrl+Z = Undo.")
        self.lbl_status.setStyleSheet("background-color: #252526; color: #B0BEC5; border: 1px solid #3C3C3C; padding: 6px; border-radius: 4px;")
        self.lbl_status.setWordWrap(True)
        left_layout.addWidget(self.lbl_status)
        left_layout.addStretch()

        # =====================================================================
        # COLUMN 2 (CENTER): WORKSPACE TABS (1: QUANTIFICATION, 2: NUCLEAR FOCI)
        # =====================================================================
        self.center_tabs = QTabWidget()
        self.center_tabs.setStyleSheet("""
            QTabBar::tab {
                font-size: 12px;
                font-weight: bold;
                padding: 7px 16px;
            }
            QTabBar::tab:selected {
                background-color: #1f4e78;
                color: white;
            }
        """)
        main_layout.addWidget(self.center_tabs, stretch=1)

        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(4, 4, 4, 4)
        self.center_tabs.addTab(center_panel, "1. Fluorescence Intensity && Colocalization")

        rgb_bar = QGroupBox("Channel Display && Zoom Controls")
        rgb_bar.setStyleSheet("QGroupBox { font-size: 11.5px; font-weight: bold; } QCheckBox, QPushButton { font-size: 11.5px; }")
        rgb_layout = QHBoxLayout()
        rgb_layout.setAlignment(Qt.AlignCenter)

        self.chk_r = QCheckBox("Channel R")
        self.chk_r.setStyleSheet("color: #d32f2f; font-weight: bold;")
        self.chk_r.setChecked(True)
        self.chk_r.stateChanged.connect(self.update_display)

        self.chk_g = QCheckBox("Channel G")
        self.chk_g.setStyleSheet("color: #388e3c; font-weight: bold;")
        self.chk_g.setChecked(True)
        self.chk_g.stateChanged.connect(self.update_display)

        self.chk_b = QCheckBox("Channel B")
        self.chk_b.setStyleSheet("color: #1976d2; font-weight: bold;")
        self.chk_b.setChecked(True)
        self.chk_b.stateChanged.connect(self.update_display)

        self.chk_bf = QCheckBox("Brightfield (Gray)")
        self.chk_bf.setStyleSheet("color: #cfd8dc; font-weight: bold;")
        self.chk_bf.setChecked(False)
        self.chk_bf.stateChanged.connect(self.update_display)

        btn_reset_zoom = QPushButton("Reset Zoom")
        btn_reset_zoom.clicked.connect(self.reset_zoom)

        rgb_layout.addWidget(self.chk_r)
        rgb_layout.addSpacing(12)
        rgb_layout.addWidget(self.chk_g)
        rgb_layout.addSpacing(12)
        rgb_layout.addWidget(self.chk_b)
        rgb_layout.addSpacing(12)
        rgb_layout.addWidget(self.chk_bf)
        rgb_layout.addSpacing(15)
        rgb_layout.addWidget(btn_reset_zoom)
        rgb_bar.setLayout(rgb_layout)
        center_layout.addWidget(rgb_bar)

        self.fig = Figure(facecolor="#181818")
        self.canvas = FigureCanvas(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.ax.axis("off")
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        center_layout.addWidget(self.canvas, stretch=1)

        self.canvas.mpl_connect("scroll_event", self.on_scroll_zoom)
        self.canvas.mpl_connect("button_press_event", self.on_mouse_press)
        self.canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.canvas.mpl_connect("button_release_event", self.on_mouse_release)

        # Tab 2: Dedicated Nuclear Foci & Morphometry Suite (Focinator-Style)
        self.foci_tab = NuclearFociAnalysisTab(self)
        self.center_tabs.addTab(self.foci_tab, "2. Nuclear Foci && Morphometry (DNA Damage)")
        self.center_tabs.currentChanged.connect(self.on_center_tab_changed)

        # =====================================================================
        # COLUMN 3 (RIGHT): THUMBNAIL GALLERY
        # =====================================================================
        right_panel = QWidget()
        right_panel.setFixedWidth(185)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.addWidget(right_panel)

        lbl_gallery = QLabel("Loaded Images")
        lbl_gallery.setStyleSheet("font-size: 12px; font-weight: bold;")
        lbl_gallery.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(lbl_gallery)

        row_sel_btns = QHBoxLayout()
        btn_sel_all = QPushButton("Tutte")
        btn_sel_all.setToolTip("Seleziona tutte le immagini per l'analisi")
        btn_sel_all.clicked.connect(lambda: self.set_all_thumbnails_checked(True))
        btn_sel_none = QPushButton("Nessuna")
        btn_sel_none.setToolTip("Deseleziona tutte le immagini")
        btn_sel_none.clicked.connect(lambda: self.set_all_thumbnails_checked(False))
        row_sel_btns.addWidget(btn_sel_all)
        row_sel_btns.addWidget(btn_sel_none)
        right_layout.addLayout(row_sel_btns)

        self.list_thumbnails = QListWidget()
        self.list_thumbnails.setViewMode(QListWidget.IconMode)
        self.list_thumbnails.setIconSize(QSize(170, 170))
        self.list_thumbnails.setResizeMode(QListWidget.Adjust)
        self.list_thumbnails.setMovement(QListWidget.Static)
        self.list_thumbnails.setSpacing(8)
        self.list_thumbnails.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_thumbnails.currentRowChanged.connect(self.on_thumbnail_selected)
        right_layout.addWidget(self.list_thumbnails)

    # -------------------------------------------------------------------------
    # LEFT TOOLBAR AUTO-HIDE (TAB 2) & MANUAL TOGGLE
    # -------------------------------------------------------------------------
    def toggle_left_sidebar(self):
        visible = self.scroll_left.isVisible()
        self.scroll_left.setVisible(not visible)
        self.btn_toggle_sidebar.setText("▶" if visible else "◀")

    def on_center_tab_changed(self, tab_idx):
        if tab_idx == 1:
            # Nasconde automaticamente la barra sinistra in Tab 2 (Foci) per dare spazio all'immagine
            self.scroll_left.setVisible(False)
            self.btn_toggle_sidebar.setText("▶")
        else:
            # Ripristina automaticamente la barra sinistra in Tab 1 (Fluorescence Intensity)
            self.scroll_left.setVisible(True)
            self.btn_toggle_sidebar.setText("◀")

    # -------------------------------------------------------------------------
    # WELCOME SCREEN & USER GUIDE DIALOG LAUNCHERS
    # -------------------------------------------------------------------------
    def open_welcome_screen(self):
        dlg = WelcomeScreenDialog(self)
        dlg.showMaximized()
        dlg.exec_()

    def open_user_guide(self):
        dlg = UserGuideDialog(self)
        dlg.exec_()

    # -------------------------------------------------------------------------
    # HELPER FOR COLOCALIZATION CHANNEL INDICES
    # -------------------------------------------------------------------------
    def get_coloc_channel_indices(self):
        idx = self.combo_coloc_pair.currentIndex()
        if idx == 0:
            return 0, 1  # Red + Green
        elif idx == 1:
            return 0, 2  # Red + Blue
        else:
            return 1, 2  # Green + Blue

    # -------------------------------------------------------------------------
    # SAVE / LOAD PERSISTENT AI MODEL & TEMPLATES (.aim)
    # -------------------------------------------------------------------------
    def save_ai_model(self):
        if self.trained_nuclei_clf is None:
            QMessageBox.information(self, "No Model", "Train an AI nuclei model first before saving.")
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Trained AI Nuclei Model", "Nuclei_Template_Model.aim", "AI Nuclei Model (*.aim)"
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".aim"):
            out_path += ".aim"

        ai_payload = {
            "bundle": self.trained_nuclei_clf,
            "params": {
                "nuc_prob": self.spin_nuc_prob.value(),
                "min_nuc_area": self.spin_min_nuc_area.value(),
                "min_circ": self.spin_min_circ.value(),
                "sep_diam": self.spin_sep_diam.value(),
                "is_bf": self.chk_is_bf.isChecked(),
            }
        }
        try:
            with open(out_path, "wb") as f:
                pickle.dump(ai_payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            n_tmpl = len(self.trained_nuclei_clf.get("templates", [])) if isinstance(self.trained_nuclei_clf, dict) else 0
            self.lbl_status.setText(f"Saved AI model ({n_tmpl} nuclear templates) to {Path(out_path).name}.")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Could not save AI model:\n{e}")

    def load_ai_model(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Load Trained AI Nuclei Model", "", "AI Nuclei Model (*.aim)"
        )
        if not fp:
            return
        try:
            with open(fp, "rb") as f:
                ai_payload = pickle.load(f)
            self.trained_nuclei_clf = ai_payload["bundle"]
            params = ai_payload.get("params", {})
            self.spin_nuc_prob.setValue(params.get("nuc_prob", 65))
            self.spin_min_nuc_area.setValue(params.get("min_nuc_area", 150))
            self.spin_min_circ.setValue(params.get("min_circ", 0))
            self.spin_sep_diam.setValue(params.get("sep_diam", 25))
            self.chk_is_bf.setChecked(params.get("is_bf", False))

            self.btn_apply_trained.setEnabled(True)
            self.btn_save_ai.setEnabled(True)
            n_tmpl = len(self.trained_nuclei_clf.get("templates", [])) if isinstance(self.trained_nuclei_clf, dict) else 0
            self.lbl_status.setText(f"Loaded AI model ({n_tmpl} nuclear templates) from {Path(fp).name}.")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Could not load AI model:\n{e}")

    # -------------------------------------------------------------------------
    # PROJECT SAVE, LOAD, CLOSE & UNDO HANDLERS
    # -------------------------------------------------------------------------
    def undo_last_action(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        if rec.pop_history():
            self.spin_manual_nuc.blockSignals(True)
            self.spin_manual_nuc.setValue(rec.manual_nuclei_count)
            self.spin_manual_nuc.blockSignals(False)
            self.update_display()
            self.lbl_status.setText(f"Undid last action on {rec.name}.")
        else:
            self.lbl_status.setText("Nothing to undo on this image.")

    def save_project(self):
        if not self.records:
            QMessageBox.information(self, "Empty Project", "Load at least one image before saving a project.")
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save DLFluoresenceQuantifier Project", "DLFQ_Session.cfq", "DLFQ Project (*.cfq)"
        )
        if not out_path:
            return
        if not out_path.lower().endswith(".cfq"):
            out_path += ".cfq"

        project_data = {
            "records": self.records,
            "current_idx": self.current_idx,
            "trained_nuclei_clf": self.trained_nuclei_clf,
            "settings": {
                "nuc_channel": self.spin_bf_ch.value(),
                "nuc_prob": self.spin_nuc_prob.value(),
                "min_nuc_area": self.spin_min_nuc_area.value(),
                "min_circ": self.spin_min_circ.value(),
                "sep_diam": self.spin_sep_diam.value(),
                "is_bf": self.chk_is_bf.isChecked(),
                "quant_inside_nuclei": self.chk_quant_inside_nuclei.isChecked(),
                "thresh_ch": self.combo_thresh_ch.currentIndex(),
                "ch_thresholds": [sp.value() for sp in self.spin_ch_thresholds],
                "preview_thresh": self.chk_preview_thresh.isChecked(),
                "enable_coloc": self.chk_enable_coloc.isChecked(),
                "coloc_pair": self.combo_coloc_pair.currentIndex(),
                "coloc_ta": self.spin_coloc_ta.value(),
                "coloc_tb": self.spin_coloc_tb.value(),
                "preview_coloc": self.chk_preview_coloc.isChecked(),
            }
        }

        try:
            with open(out_path, "wb") as f:
                pickle.dump(project_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            self.lbl_status.setText(f"Project saved: {Path(out_path).name}")
            QMessageBox.information(self, "Project Saved", f"Project saved successfully to:\n{out_path}")
        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Could not save project:\n{e}")

    def load_project(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Open DLFluoresenceQuantifier Project", "", "DLFQ Project (*.cfq)"
        )
        if not fp:
            return

        try:
            with open(fp, "rb") as f:
                project_data = pickle.load(f)

            self.reset_workspace(ask_confirm=False)

            self.records = project_data.get("records", [])
            self.trained_nuclei_clf = project_data.get("trained_nuclei_clf", None)
            has_model = self.trained_nuclei_clf is not None
            self.btn_apply_trained.setEnabled(has_model)
            self.btn_save_ai.setEnabled(has_model)

            settings = project_data.get("settings", {})
            self.spin_bf_ch.setValue(settings.get("nuc_channel", 3))
            self.spin_nuc_prob.setValue(settings.get("nuc_prob", 65))
            self.spin_min_nuc_area.setValue(settings.get("min_nuc_area", 150))
            self.spin_min_circ.setValue(settings.get("min_circ", 0))
            self.spin_sep_diam.setValue(settings.get("sep_diam", 25))
            self.chk_is_bf.setChecked(settings.get("is_bf", False))
            self.chk_quant_inside_nuclei.setChecked(settings.get("quant_inside_nuclei", False))

            saved_ths = settings.get("ch_thresholds", None)
            if saved_ths and len(saved_ths) == 3:
                for i, val in enumerate(saved_ths):
                    self.spin_ch_thresholds[i].setValue(val)
            else:
                legacy_val = settings.get("thresh_val", 0)
                for sp in self.spin_ch_thresholds:
                    sp.setValue(legacy_val)

            self.combo_thresh_ch.setCurrentIndex(settings.get("thresh_ch", 0))
            self.on_preview_channel_changed(self.combo_thresh_ch.currentIndex())
            self.chk_preview_thresh.setChecked(settings.get("preview_thresh", False))

            self.chk_enable_coloc.setChecked(settings.get("enable_coloc", True))
            self.combo_coloc_pair.setCurrentIndex(settings.get("coloc_pair", 0))
            self.spin_coloc_ta.setValue(settings.get("coloc_ta", 0))
            self.spin_coloc_tb.setValue(settings.get("coloc_tb", 0))
            self.chk_preview_coloc.setChecked(settings.get("preview_coloc", False))

            for rec in self.records:
                if not hasattr(rec, "history"):
                    rec.history = []
                if not hasattr(rec, "manual_nuclei_count"):
                    rec.manual_nuclei_count = 0
                pixmap = self.make_composite_pixmap(rec, thumb_size=170)
                item = QListWidgetItem(QIcon(pixmap), rec.name)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if getattr(rec, "selected", True) else Qt.Unchecked)
                item.setSizeHint(QSize(190, 215))
                self.list_thumbnails.addItem(item)

            target_idx = project_data.get("current_idx", 0)
            if self.records:
                self.list_thumbnails.setCurrentRow(min(max(0, target_idx), len(self.records) - 1))

            self.lbl_status.setText(f"Loaded project: {Path(fp).name} ({len(self.records)} images)")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", f"Could not load project:\n{e}")

    def close_project(self):
        self.reset_workspace(ask_confirm=True)

    def reset_workspace(self, ask_confirm=True):
        if ask_confirm and len(self.records) > 0:
            reply = QMessageBox.question(
                self,
                "Close Project",
                "Are you sure you want to close the current project?\nAny unsaved ROIs, masks, or settings will be lost.",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        if self.active_selector:
            self.active_selector.set_active(False)
            self.active_selector = None

        self.records = []
        self.current_idx = -1
        self.draw_mode = None
        self.trained_nuclei_clf = None
        self.xlim = None
        self.ylim = None
        self.pan_start = None

        self.list_thumbnails.clear()
        self.btn_apply_trained.setEnabled(False)
        self.btn_save_ai.setEnabled(False)
        self.spin_manual_nuc.blockSignals(True)
        self.spin_manual_nuc.setValue(0)
        self.spin_manual_nuc.blockSignals(False)
        for sp in self.spin_ch_thresholds:
            sp.setValue(0)
        self.slider_thresh.setValue(0)
        self.spin_coloc_ta.setValue(0)
        self.spin_coloc_tb.setValue(0)
        self.chk_preview_thresh.setChecked(False)
        self.chk_preview_coloc.setChecked(False)
        self.chk_quant_inside_nuclei.setChecked(False)
        self.lbl_saturation.setText("")

        self.ax.clear()
        self.ax.axis("off")
        self.canvas.draw()
        if hasattr(self, "foci_tab"):
            self.foci_tab.cache.clear()
            self.foci_tab.on_active_image_changed()
        self.lbl_status.setText("Project closed. Ready for a new session.")

    # -------------------------------------------------------------------------
    # ZOOM & PAN HANDLERS
    # -------------------------------------------------------------------------
    def reset_zoom(self):
        if self.current_idx < 0:
            return
        h, w = self.records[self.current_idx].shape
        self.xlim = (0, w)
        self.ylim = (h, 0)
        self.update_display()

    def on_scroll_zoom(self, event):
        if self.current_idx < 0 or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        base_scale = 1.25
        scale_factor = 1.0 / base_scale if event.button == "up" else base_scale

        cur_xlim = self.ax.get_xlim()
        cur_ylim = self.ax.get_ylim()

        xdata = event.xdata
        ydata = event.ydata

        new_width = (cur_xlim[1] - cur_xlim[0]) * scale_factor
        new_height = (cur_ylim[0] - cur_ylim[1]) * scale_factor

        relx = (cur_xlim[1] - xdata) / (cur_xlim[1] - cur_xlim[0])
        rely = (cur_ylim[0] - ydata) / (cur_ylim[0] - cur_ylim[1])

        h, w = self.records[self.current_idx].shape
        x_min = max(0, xdata - new_width * (1 - relx))
        x_max = min(w, xdata + new_width * relx)
        y_max = min(h, ydata + new_height * rely)
        y_min = max(0, ydata - new_height * (1 - rely))

        if (x_max - x_min) > 10 and (y_max - y_min) > 10:
            self.xlim = (x_min, x_max)
            self.ylim = (y_max, y_min)
            self.ax.set_xlim(self.xlim)
            self.ax.set_ylim(self.ylim)
            self.canvas.draw_idle()

    @staticmethod
    def _shift_bool_mask(mask, dx, dy):
        """Shifts a 2D boolean mask by integer pixel offsets (dx, dy) without wraparound."""
        if dx == 0 and dy == 0:
            return mask.copy()
        h, w = mask.shape
        out = np.zeros_like(mask, dtype=bool)
        src_x0 = max(0, -dx)
        src_x1 = min(w, w - dx)
        dst_x0 = max(0, dx)
        dst_x1 = min(w, w + dx)

        src_y0 = max(0, -dy)
        src_y1 = min(h, h - dy)
        dst_y0 = max(0, dy)
        dst_y1 = min(h, h + dy)

        if src_x1 > src_x0 and src_y1 > src_y0:
            out[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
        return out

    def on_mouse_press(self, event):
        if self.current_idx < 0 or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        # Right-click or Middle-click always pans the field of view
        if event.button in (2, 3):
            self.pan_start = (event.xdata, event.ydata)
            return

        # Left-click when NO drawing selector is active:
        # 1) If clicking inside an AI sample nucleus circle or manual/detected nucleus -> drag & move it
        # 2) Otherwise -> drag & pan the entire field of view smoothly
        if event.button == 1 and self.active_selector is None:
            rec = self.records[self.current_idx]
            ix = int(np.clip(round(event.xdata), 0, rec.shape[1] - 1))
            iy = int(np.clip(round(event.ydata), 0, rec.shape[0] - 1))

            # Check AI training nucleus circles first (newest on top)
            for idx_t in range(len(rec.nuc_train_masks) - 1, -1, -1):
                if rec.nuc_train_masks[idx_t][iy, ix]:
                    rec.push_history()
                    self.drag_nuc_target = ("train", idx_t)
                    self.drag_nuc_last_xy = (event.xdata, event.ydata)
                    self.drag_nuc_orig_mask = rec.nuc_train_masks[idx_t].copy()
                    self.drag_nuc_offset = [0, 0]
                    self.lbl_status.setText(f"Moving AI Nucleus Sample #{idx_t + 1}... (release mouse to drop)")
                    return

            # Check Manual / Detected nuclei masks
            if rec.nuclei_mask is not None and rec.nuclei_mask[iy, ix] > 0:
                nid = int(rec.nuclei_mask[iy, ix])
                rec.push_history()
                self.drag_nuc_target = ("manual", nid)
                self.drag_nuc_last_xy = (event.xdata, event.ydata)
                self.drag_nuc_orig_mask = (rec.nuclei_mask == nid)
                self.drag_nuc_offset = [0, 0]
                self.lbl_status.setText(f"Moving Nucleus #{nid}... (release mouse to drop)")
                return

            # Otherwise pan the image field with left-click drag
            self.pan_start = (event.xdata, event.ydata)

    def on_mouse_move(self, event):
        if self.current_idx < 0 or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        # Dragging a nucleus circle / mask
        if self.drag_nuc_target is not None and self.drag_nuc_last_xy is not None:
            rec = self.records[self.current_idx]
            dx_tot = int(round(event.xdata - self.drag_nuc_last_xy[0]))
            dy_tot = int(round(event.ydata - self.drag_nuc_last_xy[1]))
            if [dx_tot, dy_tot] == self.drag_nuc_offset:
                return
            self.drag_nuc_offset = [dx_tot, dy_tot]

            shifted = self._shift_bool_mask(self.drag_nuc_orig_mask, dx_tot, dy_tot)
            kind, ident = self.drag_nuc_target
            if kind == "train":
                rec.nuc_train_masks[ident] = shifted
            elif kind == "manual" and rec.nuclei_mask is not None:
                rec.nuclei_mask[rec.nuclei_mask == ident] = 0
                rec.nuclei_mask[shifted] = ident

            self.update_display()
            return

        # Panning the field of view
        if self.pan_start is not None:
            dx = self.pan_start[0] - event.xdata
            dy = self.pan_start[1] - event.ydata
            cur_xlim = self.ax.get_xlim()
            cur_ylim = self.ax.get_ylim()
            self.xlim = (cur_xlim[0] + dx, cur_xlim[1] + dx)
            self.ylim = (cur_ylim[0] + dy, cur_ylim[1] + dy)
            self.ax.set_xlim(self.xlim)
            self.ax.set_ylim(self.ylim)
            self.canvas.draw_idle()

    def on_mouse_release(self, event):
        if self.drag_nuc_target is not None:
            kind, ident = self.drag_nuc_target
            dx_tot, dy_tot = self.drag_nuc_offset
            self.drag_nuc_target = None
            self.drag_nuc_last_xy = None
            self.drag_nuc_orig_mask = None
            self.drag_nuc_offset = [0, 0]
            if dx_tot == 0 and dy_tot == 0 and self.current_idx >= 0:
                # Discard no-op undo snapshot if user merely clicked without moving
                if self.records[self.current_idx].history:
                    self.records[self.current_idx].history.pop()
            else:
                label_txt = f"AI Nucleus Sample #{ident + 1}" if kind == "train" else f"Nucleus #{ident}"
                self.lbl_status.setText(f"Moved {label_txt} (offset dx={dx_tot} px, dy={dy_tot} px). Ctrl+Z to undo.")
            return

        if event.button in (1, 2, 3):
            self.pan_start = None

    # -------------------------------------------------------------------------
    # IMAGE LOADING
    # -------------------------------------------------------------------------
    def load_and_merge_channels(self):
        dlg = MergeChannelsDialog(self)
        if dlg.exec_() != QDialog.Accepted:
            return

        loaded = {}
        ref_shape = None
        ref_dtype = None

        for key in ["R", "G", "B"]:
            fp = dlg.paths[key]
            if fp:
                arr = extract_single_channel(fp)
                if ref_shape is None:
                    ref_shape = arr.shape
                    ref_dtype = arr.dtype
                elif arr.shape != ref_shape:
                    QMessageBox.critical(
                        self, "Dimension Mismatch",
                        f"Selected images have different resolutions ({arr.shape} vs {ref_shape})."
                    )
                    return
                loaded[key] = arr

        channels_rgb = []
        for key in ["R", "G", "B"]:
            if key in loaded:
                channels_rgb.append(loaded[key])
            else:
                channels_rgb.append(np.zeros(ref_shape, dtype=ref_dtype))

        rec_name = dlg.edit_name.text().strip() or "Merged_Field"
        self.add_record(ImageRecord("Merged_Files", rec_name, channels_rgb))
        self.list_thumbnails.setCurrentRow(len(self.records) - 1)
        self.lbl_status.setText(f"Merged channels into '{rec_name}'.")

    def load_images(self):
        filepaths, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Multichannel or LIF Images",
            "",
            "Microscopy (*.lif *.tif *.tiff *.jpg *.jpeg *.png)"
        )
        if not filepaths:
            return

        for fp in filepaths:
            path = Path(fp)
            ext = path.suffix.lower()

            if ext == ".lif":
                lif = LifFile(fp)
                if lif.num_images == 0:
                    continue

                first_img = lif.get_image(0)
                dlg_ch = LifChannelColorDialog(path.name, first_img.channels, self)
                if dlg_ch.exec_() != QDialog.Accepted:
                    continue
                assignments = dlg_ch.get_assignments()

                for s_idx in range(lif.num_images):
                    img_lif = lif.get_image(s_idx)
                    raw_chs = [np.array(img_lif.get_frame(z=0, t=0, c=c)) for c in range(img_lif.channels)]
                    ref_shape = raw_chs[0].shape
                    ref_dtype = raw_chs[0].dtype

                    ordered_chs = [
                        np.zeros(ref_shape, dtype=ref_dtype),
                        np.zeros(ref_shape, dtype=ref_dtype),
                        np.zeros(ref_shape, dtype=ref_dtype),
                    ]
                    bf_plane = None

                    for ch_arr, role in zip(raw_chs, assignments):
                        if role == "Rosso (R)":
                            ordered_chs[0] = ch_arr
                        elif role == "Verde (G)":
                            ordered_chs[1] = ch_arr
                        elif role == "Blu (B) / DAPI":
                            ordered_chs[2] = ch_arr
                        elif role == "Campo chiaro (Grigi)":
                            bf_plane = ch_arr

                    img_title = getattr(img_lif, "name", "") or ""
                    img_title = img_title.strip()
                    if img_title:
                        rec_name = img_title
                    else:
                        rec_name = f"{path.stem}_Series{s_idx+1}"
                    # Evita nomi duplicati se due serie hanno lo stesso titolo
                    existing_names = {r.name for r in self.records}
                    if rec_name in existing_names:
                        rec_name = f"{rec_name}_Series{s_idx+1}"
                    self.add_record(ImageRecord(fp, rec_name, ordered_chs, brightfield=bf_plane))
            else:
                img = safe_read_image(fp)
                chs = []
                if img.ndim == 2:
                    chs.append(img)
                elif img.ndim == 3:
                    c_axis = np.argmin(img.shape)
                    for c in range(img.shape[c_axis]):
                        chs.append(np.take(img, c, axis=c_axis))
                self.add_record(ImageRecord(fp, path.stem, chs))

        if self.current_idx == -1 and len(self.records) > 0:
            self.list_thumbnails.setCurrentRow(0)

    def add_record(self, record):
        self.records.append(record)
        pixmap = self.make_composite_pixmap(record, thumb_size=170)
        item = QListWidgetItem(QIcon(pixmap), record.name)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if getattr(record, "selected", True) else Qt.Unchecked)
        item.setSizeHint(QSize(190, 215))
        self.list_thumbnails.addItem(item)

    def set_all_thumbnails_checked(self, checked):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.list_thumbnails.count()):
            it = self.list_thumbnails.item(i)
            it.setCheckState(state)
            if i < len(self.records):
                self.records[i].selected = checked

    def get_checked_records(self):
        checked = []
        for i in range(self.list_thumbnails.count()):
            if i < len(self.records):
                is_chk = self.list_thumbnails.item(i).checkState() == Qt.Checked
                self.records[i].selected = is_chk
                if is_chk:
                    checked.append(self.records[i])
        return checked

    def make_composite_pixmap(self, record, thumb_size=170):
        rgb = self.build_rgb_array(record, use_r=True, use_g=True, use_b=True)
        rgb_uint8 = (rgb * 255).astype(np.uint8)
        h, w, _ = rgb_uint8.shape
        resized = np.ascontiguousarray(cv2.resize(rgb_uint8, (thumb_size, max(1, int(thumb_size * h / w))), interpolation=cv2.INTER_AREA))
        rh, rw, _ = resized.shape
        qimg = QImage(resized.data, rw, rh, 3 * rw, QImage.Format_RGB888).copy()
        return QPixmap.fromImage(qimg)

    def on_thumbnail_selected(self, row):
        if row < 0 or row >= len(self.records):
            return
        if self.active_selector:
            self.active_selector.set_active(False)
            self.active_selector = None

        self.current_idx = row
        rec = self.records[self.current_idx]
        h, w = rec.shape
        self.xlim = (0, w)
        self.ylim = (h, 0)

        self.spin_bf_ch.setMaximum(len(rec.channels))
        self.spin_manual_nuc.blockSignals(True)
        self.spin_manual_nuc.setValue(rec.manual_nuclei_count)
        self.spin_manual_nuc.blockSignals(False)

        max_bit = 255 if rec.channels[0].dtype == np.uint8 else (4095 if rec.channels[0].max() <= 4095 else 65535)
        self.slider_thresh.setMaximum(max_bit)
        self.on_preview_channel_changed(self.combo_thresh_ch.currentIndex())

        self.check_saturation(rec)
        self.update_bit_depth_label(rec)
        self.lbl_status.setText(f"Active image: {rec.name} ({w}x{h} px, {len(rec.channels)} channels)")
        self.update_display()
        if hasattr(self, "foci_tab"):
            self.foci_tab.on_active_image_changed()

    def update_bit_depth_label(self, rec):
        if not hasattr(self, "lbl_bit_depth"):
            return
        if rec is None or not rec.channels:
            self.lbl_bit_depth.setText("Bit-Depth: No image loaded")
            return
        ch0 = rec.channels[0]
        b_info = get_bit_depth_label(ch0)
        mn, mx = int(ch0.min()), int(ch0.max())
        self.lbl_bit_depth.setText(
            f"Bit-Depth: {b_info} | Ch1 range: {mn}–{mx} | {len(rec.channels)} ch"
        )

    def convert_images_to_8bit(self, all_images=False):
        if not self.records or self.current_idx < 0:
            QMessageBox.information(self, "No Images", "Load at least one image first.")
            return
        targets = self.records if all_images else [self.records[self.current_idx]]
        mode_idx = self.combo_8bit_mode.currentIndex()
        mode_map = {0: "scale_minmax", 1: "scale_bitdepth", 2: "percentile"}
        mode = mode_map.get(mode_idx, "scale_minmax")

        converted_count = 0
        for rec in targets:
            if all(ch.dtype == np.uint8 for ch in rec.channels):
                continue
            rec.channels = [convert_channel_to_8bit(ch, mode=mode) for ch in rec.channels]
            if hasattr(rec, "_rgb_cache_key"):
                delattr(rec, "_rgb_cache_key")
            converted_count += 1

        if self.current_idx >= 0:
            rec = self.records[self.current_idx]
            self.slider_thresh.setMaximum(255)
            for sp in self.spin_ch_thresholds:
                if sp.value() > 255:
                    sp.setValue(min(255, int(round(sp.value() / 257.0))))
            self.check_saturation(rec)
            self.update_bit_depth_label(rec)
            self.update_display()
            if hasattr(self, "foci_tab"):
                self.foci_tab.on_active_image_changed()

        scope = "ALL open images" if all_images else self.records[self.current_idx].name
        self.lbl_status.setText(f"Converted {converted_count} image(s) to 8-bit ({scope}).")
        QMessageBox.information(
            self, "8-bit Conversion Complete",
            f"Converted {converted_count} image(s) to 8-bit (uint8) successfully."
        )

    def apply_analysis_to_all_images(self):
        if not self.records:
            QMessageBox.information(self, "No Images", "Load at least one image first.")
            return

        self.lbl_status.setText("Applying identical analysis to ALL open images...")
        QApplication.processEvents()

        ch_idx_nuc = max(0, self.spin_bf_ch.value() - 1)
        prob_t = self.spin_nuc_prob.value() / 100.0
        min_area = self.spin_min_nuc_area.value()
        min_circ = self.spin_min_circ.value() / 100.0
        sep_d = self.spin_sep_diam.value()
        is_bf = self.chk_is_bf.isChecked()

        def _segment_one(rec):
            img_nuc = rec.channels[min(ch_idx_nuc, len(rec.channels) - 1)]
            if img_nuc.max() == 0:
                return rec, np.zeros(rec.shape, dtype=np.int32)
            if self.trained_nuclei_clf is not None:
                masks, _ = train_and_predict_nuclei(
                    img_nuc, [], [],
                    trained_clf=self.trained_nuclei_clf,
                    est_diameter=sep_d,
                    min_nucleus_area=min_area,
                    min_circularity=min_circ,
                    prob_threshold=prob_t,
                    is_brightfield=is_bf
                )
            else:
                masks = segment_nuclei_fast_otsu(
                    img_nuc,
                    min_area=min_area,
                    min_circ=min_circ,
                    est_diam=sep_d,
                    exclude_borders=False,
                    excl_mask=rec.excl_mask
                )
            return rec, masks

        # Parallel segmentation across CPU threads for speed
        checked_recs = self.get_checked_records()
        if not checked_recs:
            QMessageBox.warning(self, "Nessuna immagine selezionata", "Spunta almeno un'immagine nella galleria a destra.")
            return
        with ThreadPoolExecutor(max_workers=4) as pool:
            for rec, masks in pool.map(_segment_one, checked_recs):
                rec.nuclei_mask = masks

        # Also run Tab 2 Foci & Morphometry batch analysis identically on all images
        if hasattr(self, "foci_tab"):
            self.foci_tab.run_analysis(all_images=True)

        self.update_display()
        self.lbl_status.setText(f"Applied identical analysis to all {len(self.records)} open images!")
        QMessageBox.information(
            self, "Batch Analysis Complete",
            f"Applied identical nuclei segmentation & analysis to all {len(self.records)} open images.\n"
            "You can now inspect results in Tab 2 or export directly to Excel / PDF."
        )

    def check_saturation(self, rec):
        saturated_channels = []
        for idx, ch in enumerate(rec.channels):
            if ch.max() == 0:
                continue
            max_possible = 255 if ch.dtype == np.uint8 else (4095 if ch.max() <= 4095 else 65535)
            sat_pixels = np.sum(ch >= max_possible)
            if sat_pixels > 0:
                perc = (sat_pixels / ch.size) * 100
                saturated_channels.append(f"Ch{idx+1} ({perc:.2f}%)")

        if saturated_channels:
            self.lbl_saturation.setText("SATURATION WARNING: " + ", ".join(saturated_channels))
        else:
            self.lbl_saturation.setText("")

    # -------------------------------------------------------------------------
    # PER-CHANNEL THRESHOLD CONTROLS (SINGLE CHANNEL & COLOCALIZATION)
    # -------------------------------------------------------------------------
    def on_preview_channel_changed(self, ch_idx):
        if 0 <= ch_idx < len(self.spin_ch_thresholds):
            val = self.spin_ch_thresholds[ch_idx].value()
            self.slider_thresh.blockSignals(True)
            self.slider_thresh.setValue(min(val, self.slider_thresh.maximum()))
            self.slider_thresh.blockSignals(False)
        self.update_display()

    def on_slider_thresh_changed(self, val):
        ch_idx = self.combo_thresh_ch.currentIndex()
        if 0 <= ch_idx < len(self.spin_ch_thresholds):
            sp = self.spin_ch_thresholds[ch_idx]
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)
        if self.chk_preview_thresh.isChecked():
            self.update_display()

    def on_channel_thresh_spin_changed(self, ch_idx, val):
        if ch_idx == self.combo_thresh_ch.currentIndex():
            self.slider_thresh.blockSignals(True)
            self.slider_thresh.setValue(min(val, self.slider_thresh.maximum()))
            self.slider_thresh.blockSignals(False)
            if self.chk_preview_thresh.isChecked():
                self.update_display()

    def suggest_otsu_single_channel(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        ch_idx = min(self.combo_thresh_ch.currentIndex(), len(rec.channels) - 1)
        valid_pixels = rec.channels[ch_idx][~rec.excl_mask]
        if valid_pixels.max() == 0:
            QMessageBox.information(self, "Empty Channel", "The selected channel is empty.")
            return
        otsu_val = int(round(filters.threshold_otsu(valid_pixels)))

        self.spin_ch_thresholds[ch_idx].setValue(otsu_val)
        self.chk_preview_thresh.setChecked(True)
        self.lbl_status.setText(f"Suggested Otsu threshold for Ch {ch_idx+1} on {rec.name}: {otsu_val}.")

    def suggest_otsu_all_channels(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        summary = []
        for c_idx in range(min(3, len(rec.channels))):
            valid_pixels = rec.channels[c_idx][~rec.excl_mask]
            if valid_pixels.max() > 0:
                otsu_val = int(round(filters.threshold_otsu(valid_pixels)))
                self.spin_ch_thresholds[c_idx].setValue(otsu_val)
                summary.append(f"Ch{c_idx+1}={otsu_val}")
            else:
                self.spin_ch_thresholds[c_idx].setValue(0)
        self.chk_preview_thresh.setChecked(True)
        self.lbl_status.setText(f"Suggested Otsu on {rec.name}: " + ", ".join(summary))

    def suggest_coloc_otsu(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        idx_a, idx_b = self.get_coloc_channel_indices()
        if idx_a >= len(rec.channels) or idx_b >= len(rec.channels):
            QMessageBox.warning(self, "Missing Channel", "One of the selected colocalization channels is not present.")
            return

        valid_a = rec.channels[idx_a][~rec.excl_mask]
        valid_b = rec.channels[idx_b][~rec.excl_mask]
        if valid_a.max() == 0 or valid_b.max() == 0:
            QMessageBox.information(self, "Empty Channel", "One of the selected channels is empty.")
            return

        otsu_a = int(round(filters.threshold_otsu(valid_a)))
        otsu_b = int(round(filters.threshold_otsu(valid_b)))

        self.spin_coloc_ta.setValue(otsu_a)
        self.spin_coloc_tb.setValue(otsu_b)
        self.chk_preview_coloc.setChecked(True)
        self.lbl_status.setText(f"Suggested Colocalization Otsu on {rec.name}: Ch A = {otsu_a}, Ch B = {otsu_b}.")

    # -------------------------------------------------------------------------
    # COMPOSITE DISPLAY & OVERLAYS
    # -------------------------------------------------------------------------
    def build_rgb_array(self, rec, use_r=True, use_g=True, use_b=True):
        # Fast cached normalization (avoids recomputing np.percentile on every pan/overlay redraw)
        cache_key = getattr(rec, "_rgb_cache_key", None)
        cur_key = (id(rec.channels[0]), len(rec.channels), rec.shape)
        if cache_key != cur_key or not hasattr(rec, "_norm_channels_cache"):
            def norm_ch(arr):
                if arr.max() == 0:
                    return np.zeros(arr.shape, dtype=np.float32)
                # Subsample for ultra-fast percentile estimation on large images
                step = max(1, max(arr.shape) // 512)
                sample = arr[::step, ::step]
                p_low, p_high = np.percentile(sample, (1, 99.5))
                if p_high <= p_low:
                    p_low, p_high = float(arr.min()), float(arr.max())
                return np.clip((arr.astype(np.float32) - p_low) / (p_high - p_low + 1e-5), 0.0, 1.0)
            rec._norm_channels_cache = [norm_ch(ch) for ch in rec.channels[:3]]
            rec._rgb_cache_key = cur_key

        norm_chs = rec._norm_channels_cache
        h, w = rec.shape
        rgb = np.zeros((h, w, 3), dtype=np.float32)

        if len(norm_chs) == 1:
            g = norm_chs[0]
            if use_r:
                rgb[:, :, 0] = g
            if use_g:
                rgb[:, :, 1] = g
            if use_b:
                rgb[:, :, 2] = g
            return rgb

        if len(norm_chs) >= 1 and use_r:
            rgb[:, :, 0] = norm_chs[0]
        if len(norm_chs) >= 2 and use_g:
            rgb[:, :, 1] = norm_chs[1]
        if len(norm_chs) >= 3 and use_b:
            rgb[:, :, 2] = norm_chs[2]

        if getattr(self, "chk_bf", None) is not None and self.chk_bf.isChecked():
            bf = getattr(rec, "brightfield", None)
            if bf is not None and bf.max() > 0:
                step = max(1, max(bf.shape) // 512)
                sample = bf[::step, ::step]
                p_low, p_high = np.percentile(sample, (1, 99.5))
                if p_high <= p_low:
                    p_low, p_high = float(bf.min()), float(bf.max())
                bf_norm = np.clip((bf.astype(np.float32) - p_low) / (p_high - p_low + 1e-5), 0.0, 1.0)
                rgb = np.clip(rgb + bf_norm[:, :, None] * 0.75, 0.0, 1.0)

        return rgb

    def update_display(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        composite = self.build_rgb_array(
            rec,
            use_r=self.chk_r.isChecked(),
            use_g=self.chk_g.isChecked(),
            use_b=self.chk_b.isChecked()
        )

        # Single-channel threshold mask preview (Magenta) using that channel's own threshold
        if self.chk_preview_thresh.isChecked():
            ch_idx = min(self.combo_thresh_ch.currentIndex(), len(rec.channels) - 1)
            th_val = self.spin_ch_thresholds[ch_idx].value()
            if th_val > 0:
                above_thresh = (rec.channels[ch_idx] > th_val) & (~rec.excl_mask)
                composite[above_thresh, 0] = 1.0
                composite[above_thresh, 1] = 0.0
                composite[above_thresh, 2] = 1.0

        # Double-labeling / Colocalization overlap mask preview (Bright Cyan)
        if self.chk_preview_coloc.isChecked():
            idx_a, idx_b = self.get_coloc_channel_indices()
            if idx_a < len(rec.channels) and idx_b < len(rec.channels):
                ta = self.spin_coloc_ta.value()
                tb = self.spin_coloc_tb.value()
                if ta > 0 or tb > 0:
                    double_pos = (
                        (rec.channels[idx_a] > ta) &
                        (rec.channels[idx_b] > tb) &
                        (~rec.excl_mask)
                    )
                    composite[double_pos, 0] = 0.0
                    composite[double_pos, 1] = 1.0
                    composite[double_pos, 2] = 1.0

        self.ax.clear()
        self.ax.imshow(composite)
        self.ax.axis("off")
        self.ax.text(
            0.015, 0.985, rec.name,
            transform=self.ax.transAxes,
            color="#FFFFFF", fontsize=11, fontweight="bold",
            ha="left", va="top", zorder=20,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#000000", alpha=0.65, edgecolor="#90CAF9", linewidth=0.9)
        )

        for _, mask in rec.roi_masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt = cnt.squeeze()
                if cnt.ndim == 2:
                    self.ax.plot(cnt[:, 0], cnt[:, 1], color="yellow", linewidth=2)

        if rec.excl_mask.any():
            contours, _ = cv2.findContours(rec.excl_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt = cnt.squeeze()
                if cnt.ndim == 2:
                    self.ax.plot(cnt[:, 0], cnt[:, 1], color="red", linewidth=2, linestyle="--")

        for mask in rec.nuc_train_masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt = cnt.squeeze()
                if cnt.ndim == 2:
                    self.ax.plot(cnt[:, 0], cnt[:, 1], color="#00e676", linewidth=2)

        for mask in rec.bg_train_masks:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                cnt = cnt.squeeze()
                if cnt.ndim == 2:
                    self.ax.plot(cnt[:, 0], cnt[:, 1], color="#ff9100", linewidth=2)

        if rec.nuclei_mask is not None and rec.nuclei_mask.max() > 0:
            for nid in range(1, rec.nuclei_mask.max() + 1):
                n_bin = (rec.nuclei_mask == nid).astype(np.uint8)
                if n_bin.sum() == 0:
                    continue
                contours, _ = cv2.findContours(n_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    cnt = cnt.squeeze()
                    if cnt.ndim == 2:
                        self.ax.plot(cnt[:, 0], cnt[:, 1], color="#00e5ff", linewidth=1.6)

        if self.xlim is not None and self.ylim is not None:
            self.ax.set_xlim(self.xlim)
            self.ax.set_ylim(self.ylim)

        self.canvas.draw()

    # -------------------------------------------------------------------------
    # ROI, MANUAL NUCLEUS TRACING & TRAINING SAMPLE DRAWING TOOLS
    # -------------------------------------------------------------------------
    def on_manual_nuclei_count_changed(self, val):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        rec.manual_nuclei_count = val
        if val > 0:
            self.lbl_status.setText(f"Manual nuclei count set to {val} for {rec.name}.")
        else:
            self.lbl_status.setText(f"Manual nuclei count reset to Auto for {rec.name}.")

    def activate_tool(self, mode):
        if self.current_idx < 0:
            return
        if self.active_selector:
            self.active_selector.set_active(False)

        self.draw_mode = mode
        if "roi" in mode:
            color = "yellow"
        elif "excl" in mode:
            color = "red"
        elif "manual_nuc" in mode:
            color = "#00e5ff"
        elif "train_nuc" in mode:
            color = "#00e676"
        else:
            color = "#ff9100"

        if "circle" in mode:
            self.lbl_status.setText("Click and drag on the image to draw a circle/ellipse.")
            self.active_selector = EllipseSelector(
                self.ax, self.on_ellipse_select, useblit=True,
                button=[1], interactive=False,
                props=dict(facecolor=color, edgecolor=color, alpha=0.35, fill=True)
            )
        elif "free" in mode:
            self.lbl_status.setText("Click polygon vertices and click the starting point to close.")
            self.active_selector = PolygonSelector(
                self.ax, self.on_polygon_select, useblit=True,
                props=dict(color=color, linewidth=2, alpha=0.8)
            )

    def on_ellipse_select(self, eclick, erelease):
        rec = self.records[self.current_idx]
        x1, y1 = eclick.xdata, eclick.ydata
        x2, y2 = erelease.xdata, erelease.ydata
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        rx, ry = abs(x2 - x1) / 2, abs(y2 - y1) / 2

        yy, xx = np.ogrid[:rec.shape[0], :rec.shape[1]]
        mask = ((xx - cx) / (rx + 1e-5))**2 + ((yy - cy) / (ry + 1e-5))**2 <= 1
        self.apply_drawn_mask(mask)

    def on_polygon_select(self, verts):
        rec = self.records[self.current_idx]
        h, w = rec.shape
        y, x = np.mgrid[:h, :w]
        coords = np.vstack((x.ravel(), y.ravel())).T
        path = MplPath(verts)
        mask = path.contains_points(coords).reshape((h, w))
        self.apply_drawn_mask(mask)

    def apply_drawn_mask(self, mask):
        rec = self.records[self.current_idx]
        rec.push_history()

        if self.draw_mode.startswith("roi"):
            roi_id = len(rec.roi_masks) + 1
            rec.roi_masks.append((f"ROI_{roi_id}", mask))
            self.lbl_status.setText(f"Added ROI_{roi_id} on {rec.name}.")
        elif self.draw_mode.startswith("excl"):
            rec.excl_mask = rec.excl_mask | mask
            self.lbl_status.setText(f"Added exclusion region on {rec.name}.")
        elif self.draw_mode.startswith("manual_nuc"):
            if rec.nuclei_mask is None:
                rec.nuclei_mask = np.zeros(rec.shape, dtype=np.int32)
            next_id = int(rec.nuclei_mask.max()) + 1
            rec.nuclei_mask[mask] = next_id
            total_traced = len(np.unique(rec.nuclei_mask)) - (1 if 0 in rec.nuclei_mask else 0)
            self.lbl_status.setText(f"Added Manual Nucleus #{next_id} (Total traced nuclei: {total_traced}).")
        elif self.draw_mode.startswith("train_nuc"):
            rec.nuc_train_masks.append(mask)
            self.lbl_status.setText(f"AI Nucleus template sample #{len(rec.nuc_train_masks)} added!")
        elif self.draw_mode.startswith("train_bg"):
            rec.bg_train_masks.append(mask)
            self.lbl_status.setText(f"AI Background/cytoplasm sample #{len(rec.bg_train_masks)} added.")

        if self.active_selector:
            self.active_selector.set_active(False)
            self.active_selector = None
        self.update_display()

    def clear_rois(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        rec.push_history()
        rec.roi_masks = []
        self.update_display()
        self.lbl_status.setText("Analysis ROIs cleared (Ctrl+Z to undo).")

    def clear_exclusions(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        rec.push_history()
        rec.excl_mask = np.zeros(rec.shape, dtype=bool)
        self.update_display()
        self.lbl_status.setText("Exclusions cleared (Ctrl+Z to undo).")

    def clear_nuclei_masks(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        rec.push_history()
        rec.nuclei_mask = None
        rec.manual_nuclei_count = 0
        self.spin_manual_nuc.blockSignals(True)
        self.spin_manual_nuc.setValue(0)
        self.spin_manual_nuc.blockSignals(False)
        self.update_display()
        self.lbl_status.setText("Nuclei masks & manual count cleared (Ctrl+Z to undo).")

    def clear_training_examples(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        rec.push_history()
        rec.nuc_train_masks = []
        rec.bg_train_masks = []
        rec.nuclei_mask = None
        self.update_display()
        self.lbl_status.setText("AI training samples cleared (Ctrl+Z to undo).")

    # -------------------------------------------------------------------------
    # INTERACTIVE TRAINING & NUCLEI SPLITTING (WITH TEMPLATE MEMORY & CIRCULARITY)
    # -------------------------------------------------------------------------
    def train_and_detect_nuclei(self):
        if self.current_idx < 0:
            return
        rec = self.records[self.current_idx]
        ch_idx = min(self.spin_bf_ch.value() - 1, len(rec.channels) - 1)
        img_nuc = rec.channels[ch_idx]

        if img_nuc.max() == 0:
            QMessageBox.warning(self, "Empty Channel", "The selected nuclei channel is empty!")
            return

        if len(rec.nuc_train_masks) == 0:
            QMessageBox.information(
                self,
                "Draw AI Training Samples First",
                "Click '+ AI Sample Nucleus (Circle)' and draw 2-4 circles "
                "inside sample nuclei (so the AI stores their chromatin & shape templates), "
                "OR use 'Draw Manual Nucleus' above to trace them directly."
            )
            return

        self.lbl_status.setText("Extracting nuclear templates, training model and splitting nuclei...")
        QApplication.processEvents()

        try:
            rec.push_history()
            prob_t = self.spin_nuc_prob.value() / 100.0
            min_area = self.spin_min_nuc_area.value()
            min_circ = self.spin_min_circ.value() / 100.0
            sep_d = self.spin_sep_diam.value()
            is_bf = self.chk_is_bf.isChecked()

            masks, clf = train_and_predict_nuclei(
                img_nuc,
                rec.nuc_train_masks,
                rec.bg_train_masks,
                trained_clf=self.trained_nuclei_clf,
                est_diameter=sep_d,
                min_nucleus_area=min_area,
                min_circularity=min_circ,
                prob_threshold=prob_t,
                is_brightfield=is_bf
            )
            self.trained_nuclei_clf = clf
            self.btn_apply_trained.setEnabled(True)
            self.btn_save_ai.setEnabled(True)

            rec.nuclei_mask = masks
            self.update_display()
            n_tmpl = len(clf.get("templates", [])) if isinstance(clf, dict) else 0
            self.lbl_status.setText(
                f"Detected {masks.max()} valid nuclei (stored {n_tmpl} templates, area >= {min_area} px) in {rec.name}!"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error during model training:\n{e}")

    def apply_existing_model(self):
        if self.current_idx < 0 or self.trained_nuclei_clf is None:
            return
        rec = self.records[self.current_idx]
        ch_idx = min(self.spin_bf_ch.value() - 1, len(rec.channels) - 1)
        img_nuc = rec.channels[ch_idx]

        self.lbl_status.setText("Applying stored nuclear templates & AI model...")
        QApplication.processEvents()

        try:
            rec.push_history()
            prob_t = self.spin_nuc_prob.value() / 100.0
            min_area = self.spin_min_nuc_area.value()
            min_circ = self.spin_min_circ.value() / 100.0
            sep_d = self.spin_sep_diam.value()
            is_bf = self.chk_is_bf.isChecked()

            masks, _ = train_and_predict_nuclei(
                img_nuc,
                [],
                [],
                trained_clf=self.trained_nuclei_clf,
                est_diameter=sep_d,
                min_nucleus_area=min_area,
                min_circularity=min_circ,
                prob_threshold=prob_t,
                is_brightfield=is_bf
            )
            rec.nuclei_mask = masks
            self.update_display()
            self.lbl_status.setText(f"Detected {masks.max()} valid nuclei (>= {min_area} px) in {rec.name}.")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error applying trained model:\n{e}")

    # -------------------------------------------------------------------------
    # QUANTIFICATION & ENGLISH EXCEL EXPORT (.XLSX) + COLOCALIZATION SHEET
    # -------------------------------------------------------------------------
    def get_effective_nuclei_count(self, rec, region_mask):
        """Returns manual override count if set (>0), otherwise counts labeled nuclei in mask."""
        if getattr(rec, "manual_nuclei_count", 0) > 0:
            return int(rec.manual_nuclei_count)
        return self.count_nuclei_in_mask(rec.nuclei_mask, region_mask)

    def quantify(self, all_images=False):
        if not self.records:
            return

        if all_images:
            target_records = self.get_checked_records()
            if not target_records:
                QMessageBox.warning(self, "Nessuna immagine selezionata", "Spunta almeno un'immagine nella galleria a destra.")
                return
        else:
            target_records = [self.records[self.current_idx]]
        ch_thresh_values = [sp.value() for sp in self.spin_ch_thresholds]
        quant_inside_nuclei = self.chk_quant_inside_nuclei.isChecked()
        do_coloc = self.chk_enable_coloc.isChecked()
        idx_a, idx_b = self.get_coloc_channel_indices()
        coloc_ta_fixed = self.spin_coloc_ta.value()
        coloc_tb_fixed = self.spin_coloc_tb.value()

        if all(t == 0 for t in ch_thresh_values) and all_images:
            reply = QMessageBox.question(
                self,
                "All Channel Thresholds Set to 0 (Auto Otsu)",
                "All channel thresholds are set to 0: the software will compute a separate Otsu threshold per channel and per image.\n"
                "To compare Control vs. Treated groups fairly, setting fixed session thresholds is recommended.\n\n"
                "Do you want to proceed anyway?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        results = []
        coloc_results = []
        rgb_names = ["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"]

        for rec in target_records:
            regions = []
            if quant_inside_nuclei and rec.nuclei_mask is not None and rec.nuclei_mask.max() > 0:
                for nuc_id in range(1, rec.nuclei_mask.max() + 1):
                    m = (rec.nuclei_mask == nuc_id) & (~rec.excl_mask)
                    if m.sum() > 0:
                        regions.append((f"Nucleus_{nuc_id}", m, 1))
            elif len(rec.roi_masks) > 0:
                for name, m in rec.roi_masks:
                    clean_m = m & (~rec.excl_mask)
                    if clean_m.sum() > 0:
                        n_nuc = self.get_effective_nuclei_count(rec, clean_m)
                        regions.append((name, clean_m, n_nuc))
            else:
                clean_m = ~rec.excl_mask
                n_nuc = self.get_effective_nuclei_count(rec, clean_m)
                regions.append(("Whole Field", clean_m, n_nuc))

            # 1. Single-Channel Quantification (using each channel's own threshold)
            for c_idx, ch_img in enumerate(rec.channels):
                if ch_img.max() == 0:
                    continue

                ch_label = rgb_names[c_idx] if c_idx < 3 else f"Channel {c_idx+1}"
                valid_pixels = ch_img[~rec.excl_mask]

                fixed_t = ch_thresh_values[c_idx] if c_idx < len(ch_thresh_values) else 0
                thresh = fixed_t if fixed_t > 0 else filters.threshold_otsu(valid_pixels)
                bg_mean = float(np.percentile(valid_pixels, 5))

                max_val_type = 255 if ch_img.dtype == np.uint8 else (4095 if ch_img.max() <= 4095 else 65535)
                has_sat = bool(np.any(valid_pixels >= max_val_type))

                for reg_name, mask, num_nuclei in regions:
                    pixels = ch_img[mask]
                    area_px = int(len(pixels))

                    mean_raw = float(np.mean(pixels))
                    perc_area_raw = float((np.sum(pixels > thresh) / area_px) * 100.0)
                    int_den_raw = float(np.sum(pixels))
                    ctcf_raw = float(int_den_raw - (area_px * bg_mean))

                    if num_nuclei > 0:
                        mean_per_nuc = round(mean_raw / num_nuclei, 4)
                        perc_area_per_nuc = round(perc_area_raw / num_nuclei, 4)
                        int_den_per_nuc = round(int_den_raw / num_nuclei, 2)
                        ctcf_per_nuc = round(ctcf_raw / num_nuclei, 2)
                    else:
                        mean_per_nuc = "N/A"
                        perc_area_per_nuc = "N/A"
                        int_den_per_nuc = "N/A"
                        ctcf_per_nuc = "N/A"

                    results.append({
                        "Image": rec.name,
                        "Channel": ch_label,
                        "Analyzed Region": reg_name,
                        "Nuclei Count": num_nuclei,
                        "Area % (Raw)": round(perc_area_raw, 3),
                        "Area % per Nucleus": perc_area_per_nuc,
                        "Mean Pixel Intensity (Raw)": round(mean_raw, 3),
                        "Mean Pixel Intensity per Nucleus": mean_per_nuc,
                        "IntDen (Raw)": round(int_den_raw, 2),
                        "IntDen per Nucleus": int_den_per_nuc,
                        "CTCF (Raw)": round(ctcf_raw, 2),
                        "CTCF per Nucleus": ctcf_per_nuc,
                        "Mean Background": round(bg_mean, 3),
                        "Total Analyzed Area (px)": area_px,
                        "Applied Threshold": round(float(thresh), 2),
                        "Saturation Detected": "YES" if has_sat else "NO",
                    })

            # 2. Double-Labeling / Colocalization Quantification
            if do_coloc and idx_a < len(rec.channels) and idx_b < len(rec.channels):
                ch_a = rec.channels[idx_a]
                ch_b = rec.channels[idx_b]
                if ch_a.max() > 0 and ch_b.max() > 0:
                    label_a = rgb_names[idx_a] if idx_a < 3 else f"Channel {idx_a+1}"
                    label_b = rgb_names[idx_b] if idx_b < 3 else f"Channel {idx_b+1}"

                    valid_a = ch_a[~rec.excl_mask]
                    valid_b = ch_b[~rec.excl_mask]

                    ta = coloc_ta_fixed if coloc_ta_fixed > 0 else float(filters.threshold_otsu(valid_a))
                    tb = coloc_tb_fixed if coloc_tb_fixed > 0 else float(filters.threshold_otsu(valid_b))

                    for reg_name, mask, num_nuclei in regions:
                        pix_a = ch_a[mask].astype(np.float64)
                        pix_b = ch_b[mask].astype(np.float64)
                        area_px = int(len(pix_a))

                        pos_a = pix_a > ta
                        pos_b = pix_b > tb
                        double_pos = pos_a & pos_b

                        perc_a = float((np.sum(pos_a) / area_px) * 100.0)
                        perc_b = float((np.sum(pos_b) / area_px) * 100.0)
                        perc_double = float((np.sum(double_pos) / area_px) * 100.0)

                        sum_a = np.sum(pix_a[pos_a])
                        sum_b = np.sum(pix_b[pos_b])
                        m1 = float(np.sum(pix_a[double_pos]) / sum_a) if sum_a > 0 else 0.0
                        m2 = float(np.sum(pix_b[double_pos]) / sum_b) if sum_b > 0 else 0.0

                        if np.std(pix_a) > 0 and np.std(pix_b) > 0:
                            pearson_r = float(np.corrcoef(pix_a, pix_b)[0, 1])
                        else:
                            pearson_r = 0.0

                        double_pos_nuclei = "N/A"
                        double_pos_nuclei_perc = "N/A"
                        if rec.nuclei_mask is not None and rec.nuclei_mask.max() > 0:
                            if quant_inside_nuclei:
                                is_dp = 1 if np.any(double_pos) else 0
                                double_pos_nuclei = is_dp
                                double_pos_nuclei_perc = round(is_dp * 100.0, 2)
                            elif num_nuclei > 0:
                                dp_count = 0
                                unique_nucs = np.unique(rec.nuclei_mask[mask])
                                for nid in unique_nucs:
                                    if nid == 0:
                                        continue
                                    n_mask = (rec.nuclei_mask == nid) & mask
                                    if np.any((ch_a[n_mask] > ta) & (ch_b[n_mask] > tb)):
                                        dp_count += 1
                                double_pos_nuclei = dp_count
                                double_pos_nuclei_perc = round((dp_count / num_nuclei) * 100.0, 2)

                        coloc_results.append({
                            "Image": rec.name,
                            "Channel Pair": f"{label_a} + {label_b}",
                            "Analyzed Region": reg_name,
                            "Total Nuclei Count": num_nuclei,
                            "Double-Positive Nuclei": double_pos_nuclei,
                            "Double-Positive Nuclei %": double_pos_nuclei_perc,
                            "Ch A Positive Area %": round(perc_a, 3),
                            "Ch B Positive Area %": round(perc_b, 3),
                            "Double-Positive Area % (A & B)": round(perc_double, 3),
                            "Manders M1 (Ch A in Ch B)": round(m1, 4),
                            "Manders M2 (Ch B in Ch A)": round(m2, 4),
                            "Pearson's r": round(pearson_r, 4),
                            "Threshold Ch A": round(float(ta), 2),
                            "Threshold Ch B": round(float(tb), 2),
                            "Total Analyzed Area (px)": area_px,
                        })

        df = pd.DataFrame(results)
        df_coloc = pd.DataFrame(coloc_results)

        # Build wide "By_Parameter" table: one row per photo (Image name only once on the left),
        # columns ordered by parameter (each parameter/channel in its own column).
        df_by_param = pd.DataFrame()
        if not df.empty:
            param_cols = [
                "Nuclei Count",
                "Area % (Raw)",
                "Area % per Nucleus",
                "Mean Pixel Intensity (Raw)",
                "Mean Pixel Intensity per Nucleus",
                "IntDen (Raw)",
                "IntDen per Nucleus",
                "CTCF (Raw)",
                "CTCF per Nucleus",
                "Mean Background",
                "Total Analyzed Area (px)",
                "Applied Threshold",
                "Saturation Detected",
            ]
            # Preserve original image order
            img_order = list(dict.fromkeys(df["Image"].tolist()))
            ch_order = list(dict.fromkeys(df["Channel"].tolist()))
            unique_regions = list(dict.fromkeys(df["Analyzed Region"].tolist()))
            use_region_col = len(unique_regions) > 1

            wide_rows = []
            if use_region_col:
                index_keys = list(dict.fromkeys(zip(df["Image"].tolist(), df["Analyzed Region"].tolist())))
            else:
                index_keys = [(im, unique_regions[0]) for im in img_order]

            for im_name, reg_name in index_keys:
                sub = df[(df["Image"] == im_name) & (df["Analyzed Region"] == reg_name)]
                row_d = {"Image": im_name}
                if use_region_col:
                    row_d["Analyzed Region"] = reg_name
                for p_col in param_cols:
                    if p_col == "Nuclei Count":
                        # Same across channels for the same image/region
                        row_d["Nuclei Count"] = sub[p_col].iloc[0] if not sub.empty else ""
                        continue
                    for ch_name in ch_order:
                        ch_sub = sub[sub["Channel"] == ch_name]
                        val = ch_sub[p_col].iloc[0] if not ch_sub.empty else ""
                        short_ch = ch_name.replace("Channel ", "Ch").replace(" (Red)", " R").replace(" (Green)", " G").replace(" (Blue)", " B")
                        row_d[f"{p_col} ({short_ch})"] = val
                wide_rows.append(row_d)

            df_by_param = pd.DataFrame(wide_rows)

        guide_data = [
            {
                "Parameter / Column": "Image",
                "Description": "Name of the analyzed image file, LIF series, or merged field.",
                "Formula / Calculation": "File or custom sample identifier."
            },
            {
                "Parameter / Column": "Channel / Channel Pair",
                "Description": "Single fluorescence channel or pair of channels evaluated for colocalization.",
                "Formula / Calculation": "Extracted directly from the raw bit-depth matrices."
            },
            {
                "Parameter / Column": "Analyzed Region",
                "Description": "Spatial region quantified (Whole Field, user-drawn ROI, or individual Nucleus_ID).",
                "Formula / Calculation": "Target mask minus any red artifact exclusion masks."
            },
            {
                "Parameter / Column": "Nuclei Count",
                "Description": "Number of nuclei in the region (from automatic detection with Min Area & Circularity filters, manual tracing, or Manual Count override).",
                "Formula / Calculation": "Manual Count override (if > 0), else count of unique valid nuclear labels."
            },
            {
                "Parameter / Column": "Area % (Raw) & Area % per Nucleus",
                "Description": "Percentage of analyzed pixels with intensity above that channel's threshold (raw and normalized per nucleus).",
                "Formula / Calculation": "(Count of pixels > Channel Threshold / Total Analyzed Area) x 100; normalized by dividing by Nuclei Count."
            },
            {
                "Parameter / Column": "Mean Pixel Intensity (Raw & per Nucleus)",
                "Description": "Average grayscale fluorescence intensity across all pixels in the analyzed region.",
                "Formula / Calculation": "IntDen (Raw) / Total Analyzed Area (px); normalized by dividing by Nuclei Count."
            },
            {
                "Parameter / Column": "IntDen (Raw & per Nucleus)",
                "Description": "Integrated Density: total cumulative sum of all pixel intensity values within the analyzed region.",
                "Formula / Calculation": "Sum of all raw pixel intensities inside the analyzed region."
            },
            {
                "Parameter / Column": "CTCF (Raw & per Nucleus)",
                "Description": "Corrected Total Cell Fluorescence: total signal after subtracting local background.",
                "Formula / Calculation": "IntDen (Raw) - (Total Analyzed Area (px) x Mean Background)"
            },
            {
                "Parameter / Column": "Mean Background",
                "Description": "Estimated baseline non-specific background intensity of the image channel.",
                "Formula / Calculation": "5th percentile of pixel intensities across all non-excluded pixels."
            },
            {
                "Parameter / Column": "Double-Positive Area % (A & B)",
                "Description": "Percentage of pixels exceeding BOTH Channel A and Channel B thresholds simultaneously.",
                "Formula / Calculation": "(Count of pixels where Ch A > Thresh A AND Ch B > Thresh B) / Total Area x 100"
            },
            {
                "Parameter / Column": "Manders M1 & M2",
                "Description": "Manders' Colocalization Coefficients: fraction of thresholded intensity in one channel overlapping the other (0 to 1).",
                "Formula / Calculation": "M1 = Sum(Ch A where Ch A > Thresh A AND Ch B > Thresh B) / Sum(Ch A where Ch A > Thresh A); M2 = inverse."
            },
            {
                "Parameter / Column": "Pearson's r",
                "Description": "Linear intensity correlation between Channel A and Channel B across all pixels in the region (-1 to +1).",
                "Formula / Calculation": "Covariance(Ch A, Ch B) / (StdDev(Ch A) x StdDev(Ch B))"
            },
            {
                "Parameter / Column": "Double-Positive Nuclei & %",
                "Description": "Number and percentage of detected/traced nuclei containing double-positive (A & B) signal.",
                "Formula / Calculation": "(Double-Positive Nuclei / Total Nuclei Count) x 100"
            },
        ]
        df_guide = pd.DataFrame(guide_data)

        default_name = "DLFQ_Session_Results.xlsx" if all_images else f"{target_records[0].name}_Results.xlsx"
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Save Excel File", default_name, "Excel (*.xlsx)"
        )
        if out_path:
            if not out_path.lower().endswith(".xlsx"):
                out_path += ".xlsx"

            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                df.to_excel(writer, index=False, sheet_name="Quantification")
                ws_data = writer.sheets["Quantification"]

                header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
                header_font = Font(color="FFFFFF", bold=True, size=11)

                for col_idx, col in enumerate(ws_data.columns, start=1):
                    cell_header = ws_data.cell(row=1, column=col_idx)
                    cell_header.fill = header_fill
                    cell_header.font = header_font
                    cell_header.alignment = Alignment(horizontal="center", vertical="center")

                    max_len = max(len(str(cell.value or "")) for cell in col)
                    ws_data.column_dimensions[cell_header.column_letter].width = max_len + 5

                    for cell in col[1:]:
                        cell.alignment = Alignment(horizontal="center")

                if not df_by_param.empty:
                    df_by_param.to_excel(writer, index=False, sheet_name="By_Parameter")
                    ws_bp = writer.sheets["By_Parameter"]

                    bp_fill = PatternFill(start_color="4A148C", end_color="4A148C", fill_type="solid")
                    for col_idx, col in enumerate(ws_bp.columns, start=1):
                        cell_header = ws_bp.cell(row=1, column=col_idx)
                        cell_header.fill = bp_fill
                        cell_header.font = header_font
                        cell_header.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

                        max_len = max(len(str(cell.value or "")) for cell in col)
                        ws_bp.column_dimensions[cell_header.column_letter].width = min(max_len + 5, 32)

                        for cell in col[1:]:
                            cell.alignment = Alignment(horizontal="left" if col_idx == 1 else "center")
                    ws_bp.freeze_panes = "B2"

                if not df_coloc.empty:
                    df_coloc.to_excel(writer, index=False, sheet_name="Colocalization")
                    ws_coloc = writer.sheets["Colocalization"]

                    coloc_fill = PatternFill(start_color="00695C", end_color="00695C", fill_type="solid")
                    for col_idx, col in enumerate(ws_coloc.columns, start=1):
                        cell_header = ws_coloc.cell(row=1, column=col_idx)
                        cell_header.fill = coloc_fill
                        cell_header.font = header_font
                        cell_header.alignment = Alignment(horizontal="center", vertical="center")

                        max_len = max(len(str(cell.value or "")) for cell in col)
                        ws_coloc.column_dimensions[cell_header.column_letter].width = max_len + 5

                        for cell in col[1:]:
                            cell.alignment = Alignment(horizontal="center")

                df_guide.to_excel(writer, index=False, sheet_name="Parameter Guide")
                ws_guide = writer.sheets["Parameter Guide"]

                guide_fill = PatternFill(start_color="2E7D32", end_color="2E7D32", fill_type="solid")
                for col_idx, col in enumerate(ws_guide.columns, start=1):
                    cell_header = ws_guide.cell(row=1, column=col_idx)
                    cell_header.fill = guide_fill
                    cell_header.font = header_font
                    cell_header.alignment = Alignment(horizontal="left", vertical="center")

                    max_len = max(len(str(cell.value or "")) for cell in col)
                    ws_guide.column_dimensions[cell_header.column_letter].width = min(max_len + 6, 85)

                    for cell in col[1:]:
                        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

            self.lbl_status.setText("Excel file exported with per-channel thresholds!")
            QMessageBox.information(
                self,
                "Export Complete",
                f"Excel file successfully saved to:\n{out_path}\n\n"
                "Includes:\n"
                "1. 'Quantification' (each channel quantified with its own threshold)\n"
                "2. 'By_Parameter' (one row per image, columns ordered by parameter)\n"
                "3. 'Colocalization' (double-labeling Area %, Manders M1/M2 & Pearson's r)\n"
                "4. 'Parameter Guide' (definitions & formulas)"
            )

    def count_nuclei_in_mask(self, nuclei_mask, region_mask):
        if nuclei_mask is None:
            return 0
        nuclei_in_region = nuclei_mask[region_mask]
        unique_ids = np.unique(nuclei_in_region)
        return int(np.sum(unique_ids > 0))


# =============================================================================
# SCIENTIFIC DARK THEME (NEUTRAL CHARCOAL PALETTE FOR FLUORESCENCE MICROSCOPY)
# =============================================================================
def apply_scientific_dark_theme(app):
    """Applies a neutral, color-accurate dark charcoal palette (#1E1E1E / #121212)
    optimized for fluorescence microscopy inspection without chromatic bias."""
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow, QDialog, QWidget {
            background-color: #1E1E1E;
            color: #E0E0E0;
            selection-background-color: #2B7DE9;
            selection-color: #FFFFFF;
        }
        QScrollArea, QScrollArea > QWidget > QWidget {
            background-color: #1E1E1E;
            border: none;
        }
        QGroupBox {
            background-color: #252526;
            border: 1px solid #3C3C3C;
            border-radius: 5px;
            margin-top: 8px;
            padding-top: 8px;
            color: #90CAF9;
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 8px;
            padding: 0 5px;
        }
        QLabel {
            background-color: transparent;
            color: #E0E0E0;
        }
        QCheckBox {
            background-color: transparent;
            color: #E0E0E0;
            spacing: 6px;
        }
        QCheckBox::indicator {
            width: 15px;
            height: 15px;
            border: 1px solid #5A5A5A;
            border-radius: 3px;
            background-color: #121212;
        }
        QCheckBox::indicator:checked {
            background-color: #2B7DE9;
            border: 1px solid #2B7DE9;
        }
        QPushButton {
            background-color: #2D2D30;
            color: #E0E0E0;
            border: 1px solid #454545;
            border-radius: 4px;
            padding: 4px 6px;
        }
        QPushButton:hover {
            background-color: #3E3E42;
            border: 1px solid #2B7DE9;
        }
        QPushButton:pressed {
            background-color: #1B4F91;
        }
        QPushButton:disabled {
            background-color: #222224;
            color: #666666;
            border: 1px solid #2E2E30;
        }
        QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QTextEdit {
            background-color: #121212;
            color: #E0E0E0;
            border: 1px solid #3C3C3C;
            border-radius: 4px;
            padding: 3px 6px;
        }
        QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QTextEdit:focus {
            border: 1px solid #2B7DE9;
        }
        QComboBox::drop-down {
            border: none;
            width: 20px;
        }
        QComboBox QAbstractItemView {
            background-color: #252526;
            color: #E0E0E0;
            border: 1px solid #3C3C3C;
            selection-background-color: #2B7DE9;
        }
        QTabWidget::pane {
            border: 1px solid #3C3C3C;
            background-color: #1E1E1E;
        }
        QTabBar::tab {
            background-color: #252526;
            color: #B0B0B0;
            border: 1px solid #3C3C3C;
            padding: 7px 16px;
            margin-right: 2px;
            border-top-left-radius: 4px;
            border-top-right-radius: 4px;
        }
        QTabBar::tab:selected {
            background-color: #1F4E78;
            color: #FFFFFF;
            border-bottom: 2px solid #2B7DE9;
        }
        QTabBar::tab:hover:!selected {
            background-color: #323234;
            color: #FFFFFF;
        }
        QTableWidget {
            background-color: #18181A;
            alternate-background-color: #222225;
            color: #E0E0E0;
            gridline-color: #333336;
            border: 1px solid #3C3C3C;
        }
        QHeaderView::section {
            background-color: #252526;
            color: #E0E0E0;
            font-weight: bold;
            padding: 5px;
            border: 1px solid #3C3C3C;
        }
        QListWidget {
            background-color: #121212;
            color: #E0E0E0;
            border: 1px solid #3C3C3C;
            border-radius: 4px;
        }
        QListWidget::item:selected {
            background-color: #1F4E78;
            color: #FFFFFF;
            border: 1px solid #2B7DE9;
            border-radius: 4px;
        }
        QSlider::groove:horizontal {
            height: 6px;
            background: #121212;
            border: 1px solid #3C3C3C;
            border-radius: 3px;
        }
        QSlider::handle:horizontal {
            background: #2B7DE9;
            width: 14px;
            margin: -5px 0;
            border-radius: 7px;
        }
        QScrollBar:vertical, QScrollBar:horizontal {
            background: #181818;
            width: 10px;
            height: 10px;
        }
        QScrollBar::handle:vertical, QScrollBar::handle:horizontal {
            background: #424245;
            border-radius: 5px;
            min-height: 20px;
        }
        QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {
            background: #5A5A5E;
        }
        QScrollBar::add-line, QScrollBar::sub-line {
            width: 0px;
            height: 0px;
        }
    """)


# =============================================================================
# HEADLESS ZERO-TOUCH AUTOMATIC BATCH ENGINE (NO GUI / NO OPERATOR INTERVENTION)
# =============================================================================
def load_records_headless(input_dir):
    """Loads all .lif, .tif, .tiff, .jpg, .jpeg, .png files from input_dir without GUI."""
    records = []
    exts = {".lif", ".tif", ".tiff", ".jpg", ".jpeg", ".png"}
    in_path = Path(input_dir)
    if in_path.is_file():
        files = [in_path]
    else:
        files = sorted([p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in exts])

    for path in files:
        ext = path.suffix.lower()
        if ext == ".lif":
            lif = LifFile(str(path))
            for s_idx in range(lif.num_images):
                img_lif = lif.get_image(s_idx)
                chs = [np.array(img_lif.get_frame(z=0, t=0, c=c)) for c in range(img_lif.channels)]
                img_title = (getattr(img_lif, "name", "") or "").strip()
                rec_name = img_title if img_title else f"{path.stem}_Series{s_idx+1}"
                if any(r.name == rec_name for r in records):
                    rec_name = f"{rec_name}_Series{s_idx+1}"
                records.append(ImageRecord(str(path), rec_name, chs))
        else:
            img = safe_read_image(str(path))
            chs = []
            if img.ndim == 2:
                chs.append(img)
            elif img.ndim == 3:
                c_axis = int(np.argmin(img.shape))
                chs = [np.take(img, c, axis=c_axis) for c in range(img.shape[c_axis])]
            records.append(ImageRecord(str(path), path.stem, chs))
    return records


def run_fully_automatic_pipeline(
    input_dir,
    output_dir=None,
    aim_model_path=None,
    nuc_channel=2,
    green_channel=1,
    red_channel=0,
    ch_thresholds=(0, 0, 0),
    do_coloc=True,
    coloc_pair=(0, 1),
    run_foci=True,
    min_nuc_area=150,
    min_nuc_circ=0.0,
    est_diam=25,
    max_workers=4
):
    """
    Runs complete nuclei segmentation, multi-channel fluorescence quantification,
    colocalization, single-nucleus foci analysis, and styled Excel export completely
    in the background without opening any GUI window or requiring user clicks.
    """
    in_path = Path(input_dir)
    base_dir = in_path.parent if in_path.is_file() else in_path
    out_path = Path(output_dir) if output_dir else base_dir / "DLFQ_Auto_Results"
    out_path.mkdir(parents=True, exist_ok=True)

    trained_clf = None
    if aim_model_path and Path(aim_model_path).exists():
        with open(aim_model_path, "rb") as f:
            loaded_aim = pickle.load(f)
            trained_clf = loaded_aim.get("bundle", loaded_aim) if isinstance(loaded_aim, dict) else loaded_aim

    records = load_records_headless(in_path)
    if not records:
        return None

    rgb_names = ["Channel 1 (Red)", "Channel 2 (Green)", "Channel 3 (Blue)"]

    def process_one(rec):
        ch_idx = min(nuc_channel, len(rec.channels) - 1)
        img_nuc = rec.channels[ch_idx]
        if trained_clf is not None:
            masks, _ = train_and_predict_nuclei(
                img_nuc, [], [],
                trained_clf=trained_clf,
                est_diameter=est_diam,
                min_nucleus_area=min_nuc_area,
                min_circularity=min_nuc_circ
            )
        else:
            masks = segment_nuclei_fast_otsu(
                img_nuc,
                min_area=min_nuc_area,
                min_circ=min_nuc_circ,
                est_diam=est_diam,
                exclude_borders=False
            )
        rec.nuclei_mask = masks
        num_nuclei = int(masks.max())

        q_rows = []
        clean_m = ~rec.excl_mask
        area_px = int(np.sum(clean_m))

        for c_i, ch_img in enumerate(rec.channels):
            if ch_img.max() == 0:
                continue
            ch_label = rgb_names[c_i] if c_i < 3 else f"Channel {c_i+1}"
            valid_pixels = ch_img[clean_m]
            fixed_t = ch_thresholds[c_i] if c_i < len(ch_thresholds) else 0
            thresh = float(fixed_t) if fixed_t > 0 else float(filters.threshold_otsu(valid_pixels))
            bg_mean = float(np.percentile(valid_pixels, 5))

            max_val_type = 255 if ch_img.dtype == np.uint8 else (4095 if ch_img.max() <= 4095 else 65535)
            has_sat = bool(np.any(valid_pixels >= max_val_type))

            mean_raw = float(np.mean(valid_pixels))
            perc_area = float((np.sum(valid_pixels > thresh) / area_px) * 100.0)
            int_den = float(np.sum(valid_pixels))
            ctcf = float(int_den - (area_px * bg_mean))

            q_rows.append({
                "Image": rec.name,
                "Channel": ch_label,
                "Analyzed Region": "Whole Field",
                "Nuclei Count": num_nuclei,
                "Area % (Raw)": round(perc_area, 3),
                "Area % per Nucleus": round(perc_area / num_nuclei, 4) if num_nuclei > 0 else "N/A",
                "Mean Pixel Intensity (Raw)": round(mean_raw, 3),
                "Mean Pixel Intensity per Nucleus": round(mean_raw / num_nuclei, 4) if num_nuclei > 0 else "N/A",
                "IntDen (Raw)": round(int_den, 2),
                "IntDen per Nucleus": round(int_den / num_nuclei, 2) if num_nuclei > 0 else "N/A",
                "CTCF (Raw)": round(ctcf, 2),
                "CTCF per Nucleus": round(ctcf / num_nuclei, 2) if num_nuclei > 0 else "N/A",
                "Mean Background": round(bg_mean, 3),
                "Total Analyzed Area (px)": area_px,
                "Applied Threshold": round(thresh, 2),
                "Saturation Detected": "YES" if has_sat else "NO",
            })

        c_rows = []
        idx_a, idx_b = coloc_pair
        if do_coloc and idx_a < len(rec.channels) and idx_b < len(rec.channels):
            ch_a, ch_b = rec.channels[idx_a], rec.channels[idx_b]
            if ch_a.max() > 0 and ch_b.max() > 0:
                label_a = rgb_names[idx_a] if idx_a < 3 else f"Channel {idx_a+1}"
                label_b = rgb_names[idx_b] if idx_b < 3 else f"Channel {idx_b+1}"
                pix_a = ch_a[clean_m].astype(np.float64)
                pix_b = ch_b[clean_m].astype(np.float64)
                ta = float(ch_thresholds[idx_a]) if (idx_a < len(ch_thresholds) and ch_thresholds[idx_a] > 0) else float(filters.threshold_otsu(pix_a))
                tb = float(ch_thresholds[idx_b]) if (idx_b < len(ch_thresholds) and ch_thresholds[idx_b] > 0) else float(filters.threshold_otsu(pix_b))
                pos_a, pos_b = pix_a > ta, pix_b > tb
                dp = pos_a & pos_b
                sum_a, sum_b = np.sum(pix_a[pos_a]), np.sum(pix_b[pos_b])
                m1 = float(np.sum(pix_a[dp]) / sum_a) if sum_a > 0 else 0.0
                m2 = float(np.sum(pix_b[dp]) / sum_b) if sum_b > 0 else 0.0
                r_val = float(np.corrcoef(pix_a, pix_b)[0, 1]) if (np.std(pix_a) > 0 and np.std(pix_b) > 0) else 0.0

                dp_nuc = "N/A"
                dp_nuc_perc = "N/A"
                if num_nuclei > 0:
                    dp_count = 0
                    for nid in range(1, num_nuclei + 1):
                        nm = (masks == nid) & clean_m
                        if np.any((ch_a[nm] > ta) & (ch_b[nm] > tb)):
                            dp_count += 1
                    dp_nuc = dp_count
                    dp_nuc_perc = round((dp_count / num_nuclei) * 100.0, 2)

                c_rows.append({
                    "Image": rec.name,
                    "Channel Pair": f"{label_a} + {label_b}",
                    "Analyzed Region": "Whole Field",
                    "Total Nuclei Count": num_nuclei,
                    "Double-Positive Nuclei": dp_nuc,
                    "Double-Positive Nuclei %": dp_nuc_perc,
                    "Ch A Positive Area %": round(float(np.mean(pos_a) * 100.0), 3),
                    "Ch B Positive Area %": round(float(np.mean(pos_b) * 100.0), 3),
                    "Double-Positive Area % (A & B)": round(float(np.mean(dp) * 100.0), 3),
                    "Manders M1 (Ch A in Ch B)": round(m1, 4),
                    "Manders M2 (Ch B in Ch A)": round(m2, 4),
                    "Pearson's r": round(r_val, 4),
                    "Threshold Ch A": round(ta, 2),
                    "Threshold Ch B": round(tb, 2),
                    "Total Analyzed Area (px)": area_px,
                })

        f_rows = []
        if run_foci:
            _, f_rows, _ = analyze_single_image_foci(
                rec,
                nuc_ch_idx=nuc_channel,
                green_ch_idx=green_channel,
                red_ch_idx=red_channel,
                use_existing_masks=True,
                min_nuc_area=min_nuc_area,
                min_nuc_circ=min_nuc_circ,
                sep_diam=est_diam
            )

        return q_rows, c_rows, f_rows

    all_q, all_c, all_f = [], [], []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for q_r, c_r, f_r in pool.map(process_one, records):
            all_q.extend(q_r)
            all_c.extend(c_r)
            all_f.extend(f_r)

    # Recalibrate Nuclear Health Index (%) against first image baseline if foci were run
    if all_f:
        first_img = records[0].name
        ctrl_rows = [r for r in all_f if r["Image"] == first_img] or all_f
        med_area = float(np.median([r["Area (px)"] for r in ctrl_rows])) or 1.0
        med_int = float(np.median([r["Nucleus Mean Intensity"] for r in ctrl_rows])) or 1.0
        for r in all_f:
            s_shape = 0.5 * (r["Circularity Index"] + r["Solidity"])
            s_size = float(np.exp(-abs(r["Area (px)"] - med_area) / med_area))
            s_chrom = float(np.exp(-abs(r["Nucleus Mean Intensity"] - med_int) / med_int))
            nhs = 100.0 * (0.4 * s_shape + 0.3 * s_size + 0.3 * s_chrom)
            r["Nuclear Health Index (%)"] = round(float(np.clip(nhs, 0.0, 100.0)), 2)

    excel_file = out_path / "DLFQ_Automatic_Report.xlsx"
    with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
        header_font = Font(color="FFFFFF", bold=True, size=11)

        df_q = pd.DataFrame(all_q)
        df_q.to_excel(writer, index=False, sheet_name="Quantification")
        ws_q = writer.sheets["Quantification"]
        fill_q = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        for col_idx, col in enumerate(ws_q.columns, start=1):
            ch = ws_q.cell(row=1, column=col_idx)
            ch.fill, ch.font = fill_q, header_font
            ch.alignment = Alignment(horizontal="center", vertical="center")
            ws_q.column_dimensions[ch.column_letter].width = max(len(str(c.value or "")) for c in col) + 5

        if all_c:
            df_c = pd.DataFrame(all_c)
            df_c.to_excel(writer, index=False, sheet_name="Colocalization")
            ws_c = writer.sheets["Colocalization"]
            fill_c = PatternFill(start_color="00695C", end_color="00695C", fill_type="solid")
            for col_idx, col in enumerate(ws_c.columns, start=1):
                ch = ws_c.cell(row=1, column=col_idx)
                ch.fill, ch.font = fill_c, header_font
                ch.alignment = Alignment(horizontal="center", vertical="center")
                ws_c.column_dimensions[ch.column_letter].width = max(len(str(c.value or "")) for c in col) + 5

        if all_f:
            df_f = pd.DataFrame(all_f)
            df_f.to_excel(writer, index=False, sheet_name="Single_Nucleus_Foci")
            ws_f = writer.sheets["Single_Nucleus_Foci"]
            fill_f = PatternFill(start_color="4A148C", end_color="4A148C", fill_type="solid")
            for col_idx, col in enumerate(ws_f.columns, start=1):
                ch = ws_f.cell(row=1, column=col_idx)
                ch.fill, ch.font = fill_f, header_font
                ch.alignment = Alignment(horizontal="center", vertical="center")
                ws_f.column_dimensions[ch.column_letter].width = max(len(str(c.value or "")) for c in col) + 5

    return excel_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DLFluorescenceQuantifier")
    parser.add_argument("--auto", type=str, default="", help="Input folder (or file) for silent zero-GUI batch processing")
    parser.add_argument("--out", type=str, default="", help="Output folder for automatic Excel report")
    parser.add_argument("--model", type=str, default="", help="Optional path to pre-trained .aim nuclei model")
    parser.add_argument("--nuc-ch", type=int, default=3, help="1-based Nuclei channel index (default: 3 = Blue/DAPI)")
    parser.add_argument("--green-ch", type=int, default=2, help="1-based Green channel index (default: 2)")
    parser.add_argument("--red-ch", type=int, default=1, help="1-based Red channel index (default: 1)")
    parser.add_argument("--thresh", type=str, default="0,0,0", help="Comma-separated R,G,B thresholds (0 = auto Otsu)")
    parser.add_argument("--min-area", type=int, default=150, help="Minimum nucleus area in pixels (default: 150)")
    parser.add_argument("--diam", type=int, default=25, help="Estimated nucleus diameter in pixels (default: 25)")
    parser.add_argument("--no-foci", action="store_true", help="Skip single-nucleus foci analysis")
    parser.add_argument("--no-coloc", action="store_true", help="Skip colocalization analysis")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker threads (default: 4)")
    args, _ = parser.parse_known_args()

    if args.auto:
        t_parts = [int(float(x.strip())) for x in args.thresh.split(",") if x.strip()]
        while len(t_parts) < 3:
            t_parts.append(0)
        run_fully_automatic_pipeline(
            input_dir=args.auto,
            output_dir=args.out or None,
            aim_model_path=args.model or None,
            nuc_channel=max(0, args.nuc_ch - 1),
            green_channel=max(0, args.green_ch - 1),
            red_channel=max(0, args.red_ch - 1),
            ch_thresholds=tuple(t_parts[:3]),
            do_coloc=not args.no_coloc,
            coloc_pair=(max(0, args.red_ch - 1), max(0, args.green_ch - 1)),
            run_foci=not args.no_foci,
            min_nuc_area=args.min_area,
            est_diam=args.diam,
            max_workers=max(1, args.workers),
        )
        sys.exit(0)

    app = QApplication(sys.argv)
    _no_wheel_filter = NoWheelEventFilter(app)
    app.installEventFilter(_no_wheel_filter)
    apply_scientific_dark_theme(app)
    app.setQuitOnLastWindowClosed(False)
    welcome = WelcomeScreenDialog()
    welcome.showMaximized()
    if welcome.exec_() == QDialog.Accepted:
        window = DLFluoresenceQuantifier()
        app.setQuitOnLastWindowClosed(True)
        window.showMaximized()
        sys.exit(app.exec_())
    else:
        sys.exit(0)