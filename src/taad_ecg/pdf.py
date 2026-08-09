"""Extract a model-ready 12-lead waveform from a supported vector ECG PDF.

Output format matches the training .npy files:
  - shape (12, 1000)
  - short leads (I, III, aVR~V6): 250 points at [0:250], rest zeros
  - long lead II: ~1000 points at [0:1000]
  - lead order: I, II_L, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6
"""

import re

import fitz  # PyMuPDF
import numpy as np
from pdfminer.converter import PDFPageAggregator
from pdfminer.layout import LAParams, LTCurve, LTText
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage, PDFTextExtractionNotAllowed
from pdfminer.pdfparser import PDFParser

# ======================== PDF layout constants ========================
# Curve index → lead name (based on pdfminer spatial extraction order)
CURVE_TO_LEAD = {
    0: "I", 1: "II", 2: "V1", 3: "V2", 4: "V3",
    5: "V4", 6: "V5", 7: "V6", 8: "III",
    9: "aVR", 10: "aVL", 11: "aVF", 12: "II_L"
}
# Final output array index for each lead
LEAD_TO_INDEX = {
    "I": 0, "II_L": 1, "III": 2, "aVR": 3, "aVL": 4, "aVF": 5,
    "V1": 6, "V2": 7, "V3": 8, "V4": 9, "V5": 10, "V6": 11
}
SHORT_LEAD_POINTS = 250
LONG_LEAD_POINTS = 1000


# ======================== Low-level PDF curve extraction ========================

def _k1(points):
    dx, dy = 0, 0
    for i in range(len(points) - 1):
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        dx += abs(x1 - x2)
        dy += abs(y1 - y2)
    return not (dx == 0 and dy == 0)


def _two_line_connect(current_line, next_line):
    x1, y1 = current_line[-1]
    x2, y2 = next_line[0]
    return (abs(x1 - x2) + abs(y1 - y2)) < 1


def _is_notation(current_curve):
    if len(current_curve) < 5:
        return False
    p1 = [current_curve[0][1][0] - current_curve[0][0][0],
          current_curve[0][1][1] - current_curve[0][0][1]]
    p2 = [current_curve[1][1][0] - current_curve[1][0][0],
          current_curve[1][1][1] - current_curve[1][0][1]]
    p3 = [current_curve[2][1][0] - current_curve[2][0][0],
          current_curve[2][1][1] - current_curve[2][0][1]]
    p5 = [current_curve[4][1][0] - current_curve[4][0][0],
          current_curve[4][1][1] - current_curve[4][0][1]]
    if (np.dot(p1, p2) < 1e-4 and np.dot(p2, p3) < 1e-4
            and abs(p1[0] - p5[0]) < 1 and abs(p1[0]) + abs(p2[1]) > 10):
        return True
    return False


def _extract_curve_data(pdf_path):
    """Extract vector curve data from first page of ECG PDF using pdfminer."""
    try:
        fp = open(pdf_path, 'rb')
        parser = PDFParser(fp)
        doc = PDFDocument(parser)
        if not doc.is_extractable:
            raise PDFTextExtractionNotAllowed

        rsrcmgr = PDFResourceManager()
        laparams = LAParams()
        device = PDFPageAggregator(rsrcmgr, laparams=laparams)
        interpreter = PDFPageInterpreter(rsrcmgr, device)

        count = 0
        points = []
        text = []
        for page in PDFPage.create_pages(doc):
            count += 1
            interpreter.process_page(page)
            layout = device.get_result()
            if count == 1:
                for x in layout:
                    if isinstance(x, LTCurve):
                        if _k1(x.pts):
                            points.append(x.pts)
                    if isinstance(x, LTText):
                        text.append(x.get_text())
        fp.close()

        curves = []
        current_curve = []
        notation = []
        for i in range(len(points) - 1):
            current_line = points[i]
            next_line = points[i + 1]
            for j in range(len(current_line) - 1):
                current_curve.append([current_line[j], current_line[j + 1]])
            if _two_line_connect(current_line, next_line) and i < (len(points) - 2):
                continue
            else:
                if len(current_curve) == 5 and _is_notation(current_curve):
                    notation.append(current_curve)
                elif len(current_curve) > 10:
                    curves.append(current_curve)
                current_curve = []

        # Filter and extract point coordinates
        curves_clean = []
        for curve in curves:
            if len(curve) < 100:
                continue
            curve_pts = []
            for p in curve[:-1]:
                if p[0][0] > 0:
                    curve_pts.append([p[0][0], p[0][1]])
            if len(curve_pts) >= 100:
                curve_pts.append([curve[-1][0][0], curve[-1][0][1]])
                curve_pts.append([curve[-1][1][0], curve[-1][1][1]])
                curves_clean.append(curve_pts)

        return curves_clean, notation, text

    except Exception as e:
        print(f"Error extracting curves from {pdf_path}: {e}")
        return [], [], []


# ======================== Calibration scale ========================

def _compute_scale(curves, notation):
    """
    Compute mV scale factor from calibration notation marks and/or
    leading calibration pulses in lead curves.
    """
    # Method 1: from notation marks
    scale_y_note = 0
    if notation:
        for lines in notation:
            if len(lines) > 4:
                scale_y_note += (abs(lines[1][1][1] - lines[1][0][1]) +
                                 abs(lines[3][1][1] - lines[3][0][1])) / 2
        scale_y_note /= max(len(notation), 1)

    # Method 2: from leading calibration pulses in curves
    scale_y_curve = 0
    num_detected = 0
    # Check leads that typically have calibration pulses (I, II, III, II_L)
    for idx in [0, 1, 8, 12]:
        if idx >= len(curves) or len(curves[idx]) < 6:
            continue
        pts = curves[idx][:6]
        l1 = [pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]]
        l2 = [pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]]
        l3 = [pts[3][0] - pts[2][0], pts[3][1] - pts[2][1]]
        l5 = [pts[5][0] - pts[4][0], pts[5][1] - pts[4][1]]
        if (np.dot(l1, l2) < 1e-4 and np.dot(l2, l3) < 1e-4
                and abs(l1[0] - l5[0]) < 1 and abs(l1[0]) + abs(l2[1]) > 10):
            # Remove calibration pulse from curve
            curves[idx] = curves[idx][6:]
            num_detected += 1
            scale_y_curve = (abs(l2[1]) + scale_y_curve * (num_detected - 1)) / num_detected

    # Combine both estimates
    if scale_y_note > 0 and scale_y_curve > 0:
        if min(scale_y_note, scale_y_curve) / max(scale_y_note, scale_y_curve) > 0.9:
            return (scale_y_note + scale_y_curve) / 2
    return max(scale_y_note, scale_y_curve) if max(scale_y_note, scale_y_curve) > 0 else 1.0


def _compute_baselines(notation):
    """Compute baseline y-coordinates from notation marks (4 rows)."""
    baselines = []
    if notation and len(notation) >= 3:
        for i in range(min(4, len(notation))):
            baselines.append(notation[i][0][0][1])
    return baselines


# ======================== Resample by x-coordinate ========================

def _resample_by_x(xy_points, n_points):
    """
    Resample a curve [(x,y), ...] to n_points uniformly spaced in x,
    using linear interpolation. Returns y-values only.
    """
    pts = np.array(xy_points)
    x, y = pts[:, 0], pts[:, 1]
    # Sort by x
    order = np.argsort(x)
    x_sorted, y_sorted = x[order], y[order]
    # Uniform x grid
    x_new = np.linspace(x_sorted[0], x_sorted[-1], n_points)
    y_new = np.interp(x_new, x_sorted, y_sorted)
    return y_new


# ======================== Curves → 12-lead array ========================

def _curves_to_12lead(curves, notation):
    """
    Convert extracted PDF curves into (12, 1000) array matching training format.

    Each short lead is resampled to 250 points at [0:250].
    Long lead II is resampled to 1000 points.
    """
    if len(curves) < 12:
        return None

    scale_y = _compute_scale(curves, notation)
    baselines = _compute_baselines(notation)

    # Row baseline mapping: which notation row provides the baseline for each lead
    # PDF rows: row0 (I/aVR/V1/V4), row1 (II/aVL/V2/V5), row2 (III/aVF/V3/V6), row3 (II_L)
    lead_to_row = {
        "I": 0, "aVR": 0, "V1": 0, "V4": 0,
        "II": 1, "aVL": 1, "V2": 1, "V5": 1,
        "III": 2, "aVF": 2, "V3": 2, "V6": 2,
        "II_L": 3,
    }

    signal = np.zeros((12, 1000), dtype=np.float64)

    for curve_idx, lead_name in CURVE_TO_LEAD.items():
        if curve_idx >= len(curves):
            continue
        if lead_name == "II":
            # Short lead II — skip, we use II_L (long) for index 1
            continue

        out_idx = LEAD_TO_INDEX.get(lead_name)
        if out_idx is None:
            continue

        xy_pts = curves[curve_idx]  # [(x, y), ...]
        if len(xy_pts) < 10:
            continue

        # Determine baseline
        row = lead_to_row.get(lead_name, 0)
        if row < len(baselines):
            baseline_y = baselines[row]
        else:
            # Fallback: use median y of first few points
            baseline_y = np.median([p[1] for p in xy_pts[:20]])

        # Determine target length
        is_long = (lead_name == "II_L")
        n_pts = LONG_LEAD_POINTS if is_long else SHORT_LEAD_POINTS

        # Resample uniformly by x-coordinate
        y_resampled = _resample_by_x(xy_pts, n_pts)

        # Convert to mV: (y - baseline) / scale
        y_mv = (y_resampled - baseline_y) / scale_y

        # Place in output array
        signal[out_idx, :n_pts] = y_mv

    return signal


# ======================== Text / Metadata extraction ========================

def _extract_text_pymupdf(pdf_path):
    doc = fitz.open(pdf_path)
    blocks = []
    for page in doc:
        blocks.append(page.get_text("text"))
    doc.close()
    return [re.sub(r'[ \t]+', ' ', b.strip()) for b in blocks if b.strip()]


def _extract_diagnosis(text_input):
    all_lines = []
    if isinstance(text_input, str):
        all_lines = text_input.split('\n')
    elif isinstance(text_input, list):
        for item in text_input:
            all_lines.extend(item.split('\n'))

    clean_list = [line.strip() for line in all_lines if line.strip()]
    diagnosis_lines = []
    pattern_numbered = re.compile(r'^\d+\s*[.、．]\s*.+')
    pattern_normal = re.compile(r'.*正常心电图.*')
    exclude_keywords = [
        "年龄", "性别", "病区", "床号", "门诊", "住院", "医师", "日期",
        "bpm", "ms", "mm/mv", "mm/sec", "Hz", "复旦大学", "参考",
        "心电图诊断", "QRS", "P-R", "QT", "滤波", "增益", "I", "II", "aVR"
    ]

    for line in clean_list:
        if pattern_numbered.match(line):
            if "Hz" not in line and "ms" not in line:
                diagnosis_lines.append(line)
            continue
        if pattern_normal.match(line):
            diagnosis_lines.append(line.replace('\xa0', '').strip())
            continue
        is_candidate = (
            re.search(r'[\u4e00-\u9fa5]', line) and len(line) > 3 and
            not any(kw in line for kw in exclude_keywords) and
            not re.match(r'^\d+$', line)
        )
        if is_candidate:
            medical_keywords = [
                "窦性", "阻滞", "心律", "早搏", "肥大", "ST", "T波", "心肌", "电轴",
                "改变", "高电压", "压低", "抬高", "心动", "心房", "心室", "颤动", "扑动",
                "交界", "室上", "起搏", "逸搏", "传导", "束支", "预激", "旁路", "低电压",
                "梗死", "缺血",
            ]
            if any(mkw in line for mkw in medical_keywords):
                diagnosis_lines.append(line)

    diagnosis_lines = list(set(diagnosis_lines))
    diagnosis_lines.sort(key=lambda s: int(m.group(1)) if (m := re.match(r'^(\d+)', s)) else 999)
    return "; ".join(diagnosis_lines)


def _extract_metadata(text_blocks):
    full_text = '\n'.join(text_blocks) if isinstance(text_blocks, list) else text_blocks
    meta = {}
    m = re.search(r'(\d+)岁', full_text)
    meta['age'] = int(m.group(1)) if m else None
    m = re.search(r'\n(男|女)\n', full_text)
    meta['gender'] = m.group(1) if m else None
    for pat, key in [
        (r'\(60[～~]100\)\s*[↑↓]?\s*(\d+)', 'heart_rate'),
        (r'\(120[～~]200\)\s*[↑↓]?\s*(\d+)', 'PR_ms'),
        (r'\(60[～~]120\)\s*[↑↓]?\s*(\d+)', 'QRS_ms'),
        (r'\(-30[～~]90\)\s*[↑↓]?\s*(-?\d+)', 'QRS_axis'),
        (r'\(350[～~]440\)\s*[↑↓]?\s*(\d+)', 'QTc_ms'),
    ]:
        m = re.search(pat, full_text)
        meta[key] = int(m.group(1)) if m else None
    m = re.search(r'\(-30[～~]90\)\s*[↑↓]?\s*-?\d+\n(\d+)\n\(350[～~]440\)', full_text)
    meta['QT_ms'] = int(m.group(1)) if m else None
    meta['ecg_phenotype'] = _extract_diagnosis(text_blocks)
    return meta


# ======================== Public API ========================

def process_ecg_pdf(pdf_path: str) -> dict:
    """
    Process a supported vector ECG PDF file.

    Patient names, identifiers, dates, and raw PDF text are intentionally not
    returned by this public parser.

    Returns:
        dict:
            signal: np.ndarray (12, 1000) matching training npy format
            signal_display: np.ndarray (12, 1000) for visualization (full resolution)
            metadata: dict
            success: bool
            error_msg: str
    """
    result = {"signal": None, "signal_display": None, "metadata": {},
              "success": False, "error_msg": ""}

    try:
        text_blocks = _extract_text_pymupdf(pdf_path)
        metadata = _extract_metadata(text_blocks)
        result["metadata"] = metadata

        curves, notation, _ = _extract_curve_data(pdf_path)

        if not curves or len(curves) < 12:
            result["error_msg"] = (
                f"Found {len(curves)} waveform curves; at least 12 are required. "
                "The PDF may be scanned or use an unsupported vector layout."
            )
            return result

        # Model input: 250pts/short lead, 1000pts/long lead
        signal = _curves_to_12lead(curves, notation)
        if signal is None:
            result["error_msg"] = "Waveform conversion failed."
            return result

        # Display version: resample all leads to 1000pts for smooth visualization
        signal_display = _make_display_signal(curves, notation)

        result["signal"] = signal
        result["signal_display"] = signal_display
        result["success"] = True
        return result

    except Exception as e:
        result["error_msg"] = f"PDF processing failed: {str(e)}"
        return result


def _make_display_signal(curves, notation):
    """
    Create a (12, 1000) array for the 4×3+1 paper layout display.

    Each short lead's 250 points are placed at the correct column position:
      col 0 (I, II, III):     [0:250]
      col 1 (aVR, aVL, aVF): [250:500]
      col 2 (V1, V2, V3):    [500:750]
      col 3 (V4, V5, V6):    [750:1000]
    Long lead II fills [0:1000].
    """
    scale_y = _compute_scale(curves, notation)
    baselines = _compute_baselines(notation)
    lead_to_row = {
        "I": 0, "aVR": 0, "V1": 0, "V4": 0,
        "II": 1, "aVL": 1, "V2": 1, "V5": 1,
        "III": 2, "aVF": 2, "V3": 2, "V6": 2,
        "II_L": 3,
    }
    # Which column each lead occupies in the 4×3 grid
    lead_to_col = {
        "I": 0, "II": 0, "III": 0,
        "aVR": 1, "aVL": 1, "aVF": 1,
        "V1": 2, "V2": 2, "V3": 2,
        "V4": 3, "V5": 3, "V6": 3,
        "II_L": -1,  # full width
    }

    signal = np.zeros((12, 1000), dtype=np.float64)

    for curve_idx, lead_name in CURVE_TO_LEAD.items():
        if curve_idx >= len(curves):
            continue
        if lead_name == "II":
            continue
        out_idx = LEAD_TO_INDEX.get(lead_name)
        if out_idx is None:
            continue
        xy_pts = curves[curve_idx]
        if len(xy_pts) < 10:
            continue
        row = lead_to_row.get(lead_name, 0)
        baseline_y = baselines[row] if row < len(baselines) else np.median([p[1] for p in xy_pts[:20]])

        is_long = (lead_name == "II_L")
        if is_long:
            y_resampled = _resample_by_x(xy_pts, 1000)
            signal[out_idx, :] = (y_resampled - baseline_y) / scale_y
        else:
            col = lead_to_col[lead_name]
            col_start = col * 250
            y_resampled = _resample_by_x(xy_pts, 250)
            signal[out_idx, col_start:col_start + 250] = (y_resampled - baseline_y) / scale_y

    return signal
