from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
from pathlib import Path
import sys

__dir__ = os.path.dirname(os.path.abspath(__file__))
sys.path.append(__dir__)
sys.path.insert(0, os.path.abspath(os.path.join(__dir__, '..')))

os.environ['FLAGS_allocator_strategy'] = 'auto_growth'
import argparse
import numpy as np
import copy
import time
import cv2
import json
import yaml
from PIL import Image
from tools.utils.utility import get_image_file_list, check_and_read
from tools.infer_det import OpenDetector
from tools.engine.config import Config
from tools.infer.utility import get_rotate_crop_image, get_minarea_rect_crop, draw_ocr_box_txt
from tools.utils.logging import get_logger
from tools.eval_svtrv2_uap import UAPRecognizer, load_char_list_from_postprocess
from tools.uap_utils import (
    build_case_insensitive_lexicon,
    collapse_ctc_best,
    ctc_greedy_decode,
    ctc_rescore_candidates,
    custom_mean,
    expand_case_insensitive_candidates,
    generate_candidates,
    load_word_dictionary,
    route_uap,
)

root_dir = Path(__file__).resolve().parent
DEFAULT_CFG_PATH_DET = str(root_dir / '../configs/det/dbnet/repvit_db.yml')
DEFAULT_CFG_PATH_REC_SERVER = str(root_dir /
                                  '../configs/rec/svtrv2/svtrv2_ch.yml')
DEFAULT_CFG_PATH_REC = str(root_dir / '../configs/rec/svtrv2/repsvtr_ch.yml')

# Default values used when running:
#   python tools/final.py
DEFAULT_RUN_CONFIG = {
    'det_algorithm': 'craft',
    'craft_model_path': 'craft_mlt_25k.pth',
    'input_dir': 'LOT_CARD_2_68-1_6512c139', #전처리 이미지와 상우 json 들어있는 파일이름
    'rois': [[1505, 2305, 2121, 9209]], #1505, 2305, 2121, 9209
    'json_select_mode': 'center',
    'rec_config': 'configs/rec/svtrv2/ko_repsvtr.yml',
    'rec_checkpoint': 'output/rec/ko_repsvtr/best.pth',
    'dict_path': 'full_name_dict.txt',
    'save_dir': 'output/test_results',
    'is_vis': True,
}

logger = get_logger()


class CraftDetector(object):
    def __init__(self,
                 model_path='craft_mlt_25k.pth',
                 use_gpu='auto',
                 canvas_size=2560,
                 mag_ratio=1.0,
                 text_threshold=0.7,
                 link_threshold=0.4,
                 low_text=0.4,
                 min_size=10,
                 poly=False):
        try:
            import torch
            from tools.craft.detection import get_detector, get_textbox
        except ImportError as exc:
            raise ImportError(
                'CRAFT detection requires torch/torchvision and the EasyOCR CRAFT '
                'files under tools/craft.'
            ) from exc

        if use_gpu == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        elif use_gpu == 'true':
            if not torch.cuda.is_available():
                raise RuntimeError('use_gpu=true was requested, but CUDA is not available.')
            device = 'cuda'
        elif use_gpu == 'false':
            device = 'cpu'
        else:
            raise ValueError(f"use_gpu must be 'auto', 'true', or 'false', got '{use_gpu}'")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f'CRAFT model file not found: {model_path}')

        self.device = device
        self.get_textbox = get_textbox
        self.detector = get_detector(
            model_path,
            device=device,
            quantize=(device == 'cpu'),
        )
        self.canvas_size = canvas_size
        self.mag_ratio = mag_ratio
        self.text_threshold = text_threshold
        self.link_threshold = link_threshold
        self.low_text = low_text
        self.min_size = min_size
        self.poly = poly

    def _boxes_from_craft_result(self, craft_result):
        boxes = []
        for poly in craft_result:
            arr = np.array(poly, dtype=np.float32).reshape(-1, 2)
            if arr.shape[0] < 4:
                continue
            if arr.shape[0] > 4:
                rect = cv2.minAreaRect(arr.astype(np.float32))
                arr = cv2.boxPoints(rect).astype(np.float32)
            boxes.append(arr[:4])
        if not boxes:
            return None
        return np.array(boxes, dtype=np.float32)

    def __call__(self,
                 img_path=None,
                 img_numpy_list=None,
                 img_numpy=None,
                 return_mask=False,
                 **kwargs):
        if img_numpy is not None:
            img_numpy_list = [img_numpy]
        elif img_path is not None:
            image_paths = get_image_file_list(img_path)
            img_numpy_list = [cv2.imread(path) for path in image_paths]
        elif img_numpy_list is None:
            raise ValueError('No input image path or numpy array.')

        results = []
        for image in img_numpy_list:
            if image is None:
                results.append({'boxes': None, 'elapse': 0.0})
                continue

            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            start = time.time()
            craft_results = self.get_textbox(
                self.detector,
                image_rgb,
                canvas_size=kwargs.get('craft_canvas_size', self.canvas_size),
                mag_ratio=kwargs.get('craft_mag_ratio', self.mag_ratio),
                text_threshold=kwargs.get('craft_text_threshold', self.text_threshold),
                link_threshold=kwargs.get('craft_link_threshold', self.link_threshold),
                low_text=kwargs.get('craft_low_text', self.low_text),
                poly=kwargs.get('craft_poly', self.poly),
                device=self.device,
                min_size=kwargs.get('craft_min_size', self.min_size),
            )
            elapsed = time.time() - start
            boxes = self._boxes_from_craft_result(craft_results[0])
            info = {'boxes': boxes, 'elapse': elapsed}
            if return_mask:
                info['mask'] = None
            results.append(info)
        return results


def draw_red_detection_boxes(image_bgr, boxes, thickness=3):
    """Draw only detection polygons in red on a copy of the input BGR image."""
    boxed = image_bgr.copy()
    for box in boxes:
        pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(boxed, [pts], isClosed=True, color=(0, 0, 255), thickness=thickness)
    return boxed


def parse_roi(value):
    parts = [int(float(part.strip())) for part in value.split(',')]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError('ROI must be x1,y1,x2,y2')
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise argparse.ArgumentTypeError('ROI must satisfy x2 > x1 and y2 > y1')
    return [x1, y1, x2, y2]


def normalize_json_box(box):
    if len(box) == 4 and not isinstance(box[0], (list, tuple)):
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

    pts = np.array(box, dtype=np.float32).reshape(-1, 2)
    x1, y1 = np.floor(pts.min(axis=0)).astype(int)
    x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
    return [int(x1), int(y1), int(x2), int(y2)]


def box_in_rois(box, rois, mode='center'):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    for rx1, ry1, rx2, ry2 in rois:
        if mode == 'center':
            if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                return True
        elif mode == 'full':
            if rx1 <= x1 and ry1 <= y1 and x2 <= rx2 and y2 <= ry2:
                return True
        elif mode == 'intersect':
            if max(x1, rx1) < min(x2, rx2) and max(y1, ry1) < min(y2, ry2):
                return True
        else:
            raise ValueError(f"Unsupported ROI select mode: {mode}")
    return False


def points_to_box(points):
    pts = np.array(points, dtype=np.float32).reshape(-1, 2)
    x1, y1 = np.floor(pts.min(axis=0)).astype(int)
    x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
    return [int(x1), int(y1), int(x2), int(y2)]


def offset_points(points, dx, dy):
    pts = np.array(points, dtype=np.float32).reshape(-1, 2)
    pts[:, 0] += dx
    pts[:, 1] += dy
    return pts.tolist()


def check_and_download_font(font_path):
    if font_path is None:
        font_path = get_default_vis_font()
    if not os.path.exists(font_path):
        cache_dir = Path.home() / '.cache' / 'openocr'
        font_path = str(cache_dir / font_path)
        if os.path.exists(font_path):
            return font_path
        logger.info(f"Downloading '{font_path}' ...")
        try:
            import urllib.request
            font_url = 'https://shuiche-shop.oss-cn-chengdu.aliyuncs.com/fonts/simfang.ttf'
            urllib.request.urlretrieve(font_url, font_path)
            logger.info(f'Downloading font success: {font_path}')
        except Exception as e:
            logger.info(f'Downloading font error: {e}')
    return font_path


def get_default_vis_font():
    candidates = [
        r'C:\Windows\Fonts\malgun.ttf',
        r'C:\Windows\Fonts\gulim.ttc',
        r'C:\Windows\Fonts\batang.ttc',
        '/System/Library/Fonts/AppleSDGothicNeo.ttc',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        './simfang.ttf',
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return './simfang.ttf'


def resolve_json_dir(json_path, image_path):
    json_dir = Path(json_path)
    if json_dir.exists():
        return json_dir

    image_dir = Path(image_path)
    if image_dir.is_file():
        image_dir = image_dir.parent
    sibling_json_dir = image_dir.parent / json_path
    if sibling_json_dir.exists():
        return sibling_json_dir

    return json_dir


def find_matching_json(image_file, json_dir):
    image_file = Path(image_file)
    json_dir = Path(json_dir)
    stem = image_file.stem
    base_stem = stem
    for suffix in ('_preprocessed_x2', '_preprocessed', '_crop_worker_column'):
        if base_stem.endswith(suffix):
            base_stem = base_stem[:-len(suffix)]
            break
    candidates = [
        json_dir / f'{stem}.json',
        json_dir / f'{stem.replace("_worker_column", "_manifest")}.json',
        json_dir / f'{base_stem}_base_ocr.json',
        json_dir / f'{base_stem}_crop_manifest.json',
    ]
    if '_crop' in stem:
        prefix = stem.split('_crop', 1)[0]
        candidates.append(json_dir / f'{prefix}_crop_manifest.json')

    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = sorted(json_dir.glob(f'{stem}*.json'))
    if not matches and '_crop' in stem:
        prefix = stem.split('_crop', 1)[0]
        matches = sorted(json_dir.glob(f'{prefix}*.json'))
    if matches:
        return matches[0]

    json_files = sorted(json_dir.glob('*.json'))
    if len(json_files) == 1:
        return json_files[0]

    raise FileNotFoundError(
        f'No matching JSON found for image {image_file.name} in {json_dir}'
    )


def build_output_json_path(output_json, image_file, json_file):
    if output_json is None:
        return None

    output_path = Path(output_json)
    if output_path.suffix.lower() == '.json':
        return str(output_path)

    output_path.mkdir(parents=True, exist_ok=True)
    return str(output_path / f'{Path(json_file).stem}_uap.json')


def sorted_boxes(dt_boxes):
    """
    Sort text boxes in order from top to bottom, left to right
    args:
        dt_boxes(array):detected text boxes with shape [4, 2]
    return:
        sorted boxes(array) with shape [4, 2]
    """
    num_boxes = dt_boxes.shape[0]
    sorted_boxes = sorted(dt_boxes, key=lambda x: (x[0][1], x[0][0]))
    _boxes = list(sorted_boxes)

    for i in range(num_boxes - 1):
        for j in range(i, -1, -1):
            if abs(_boxes[j + 1][0][1] - _boxes[j][0][1]) < 10 and (
                    _boxes[j + 1][0][0] < _boxes[j][0][0]):
                tmp = _boxes[j]
                _boxes[j] = _boxes[j + 1]
                _boxes[j + 1] = tmp
            else:
                break
    return _boxes


class OpenOCRE2E(object):

    def __init__(self,
                 mode='mobile',
                 backend='torch',
                 onnx_det_model_path=None,
                 det_checkpoint_path=None,
                 rec_config_path=None,
                 rec_checkpoint_path=None,
                 dict_path=None,
                 drop_score=0.5,
                 det_box_type='quad',
                 use_detection=True,
                 det_algorithm='db',
                 craft_model_path='craft_mlt_25k.pth',
                 craft_canvas_size=2560,
                 craft_mag_ratio=1.0,
                 craft_text_threshold=0.7,
                 craft_link_threshold=0.4,
                 craft_low_text=0.4,
                 craft_min_size=10,
                 craft_poly=False,
                 vis_font_path=None,
                 use_gpu='auto',
                 case_safe=False,
                 ignore_case=False,
                 nlow_th=0.92,
                 margin_th_l4=0.05,
                 margin_th_l8=0.03,
                 margin_th_l9=0.02,
                 max_ed2=5000):

        # Auto-switch backend for server mode
        if backend != 'torch':
            raise ValueError('UAP requires raw CTC logits, so infer_e2e_uap.py currently supports only torch backend.')
        if rec_config_path is None:
            rec_config_path = DEFAULT_CFG_PATH_REC_SERVER if mode == 'server' else DEFAULT_CFG_PATH_REC
        if rec_checkpoint_path is None:
            raise ValueError('rec_checkpoint_path is required for UAP recognition.')
        if dict_path is None:
            raise ValueError('dict_path is required for UAP recognition.')

        # Parse use_gpu parameter
        if use_gpu == 'auto':
            try:
                import torch
                device = 'gpu' if torch.cuda.is_available() else 'cpu'
            except:
                device = 'cpu'
        elif use_gpu == 'true':
            device = 'gpu'
        elif use_gpu == 'false':
            device = 'cpu'
        else:
            raise ValueError(f"use_gpu must be 'auto', 'true', or 'false', got '{use_gpu}'")

        self.use_detection = use_detection
        if self.use_detection:
            det_algorithm = det_algorithm.lower()
            if det_algorithm == 'db':
                cfg_det = Config(DEFAULT_CFG_PATH_DET).cfg  # mobile model
                cfg_det['Global']['device'] = device
                if det_checkpoint_path is not None:
                    cfg_det['Global']['pretrained_model'] = det_checkpoint_path
                self.text_detector = OpenDetector(cfg_det,
                                                  backend=backend,
                                                  onnx_model_path=onnx_det_model_path,
                                                  use_gpu=use_gpu)
            elif det_algorithm == 'craft':
                self.text_detector = CraftDetector(
                    model_path=craft_model_path,
                    use_gpu=use_gpu,
                    canvas_size=craft_canvas_size,
                    mag_ratio=craft_mag_ratio,
                    text_threshold=craft_text_threshold,
                    link_threshold=craft_link_threshold,
                    low_text=craft_low_text,
                    min_size=craft_min_size,
                    poly=craft_poly,
                )
            else:
                raise ValueError(f"det_algorithm must be 'db' or 'craft', got '{det_algorithm}'")
        else:
            self.text_detector = None

        with open(rec_config_path, 'r', encoding='utf-8') as f:
            cfg_rec = yaml.safe_load(f)
        cfg_rec = copy.deepcopy(cfg_rec)
        cfg_rec.setdefault('Global', {})
        cfg_rec['Global']['device'] = device
        cfg_rec['Global']['pretrained_model'] = rec_checkpoint_path

        self.text_recognizer = UAPRecognizer(cfg_rec, backend=backend, use_gpu=use_gpu)
        self.char_list = load_char_list_from_postprocess(self.text_recognizer.post_process_class)
        self.blank_idx = 0
        dict_words, dict_set = load_word_dictionary(dict_path)
        if ignore_case:
            self.dict_words_lookup, self.dict_set_lookup, self.dict_variants_map = build_case_insensitive_lexicon(dict_words)
        else:
            self.dict_words_lookup = dict_words
            self.dict_set_lookup = dict_set
            self.dict_variants_map = {}
        self.det_box_type = det_box_type
        self.drop_score = drop_score
        self.vis_font_path = vis_font_path
        self.case_safe = case_safe
        self.ignore_case = ignore_case
        self.nlow_th = nlow_th
        self.margin_th_l4 = margin_th_l4
        self.margin_th_l8 = margin_th_l8
        self.margin_th_l9 = margin_th_l9
        self.max_ed2 = max_ed2

        self.crop_image_res_index = 0

    def _apply_uap(self, rec_result):
        logits_TC = rec_result['raw_preds']
        probs_TC = rec_result['probs']
        values_t, indices_t = probs_TC.max(dim=-1)
        values_t = values_t.cpu().numpy()
        indices_t = indices_t.cpu().numpy()
        probs_tC = probs_TC.cpu().numpy()

        baseline_pred = ctc_greedy_decode(indices_t, self.char_list, blank_idx=self.blank_idx)
        char_probs, char_margins = collapse_ctc_best(
            values_t=values_t,
            indices_t=indices_t,
            probs_tC=probs_tC,
            blank_idx=self.blank_idx,
        )
        conf = custom_mean(char_probs)
        pred_for_lookup = baseline_pred.lower() if self.ignore_case else baseline_pred
        action, used_ed, n_low, margin_min = route_uap(
            pred=pred_for_lookup,
            char_probs=char_probs,
            char_margins=char_margins,
            dict_set=self.dict_set_lookup,
            case_safe=self.case_safe,
            nlow_th=self.nlow_th,
            margin_th_l4=self.margin_th_l4,
            margin_th_l8=self.margin_th_l8,
            margin_th_l9=self.margin_th_l9,
        )

        uap_pred = baseline_pred
        candidate_count = 0
        if action == 'RESCORE':
            candidates = generate_candidates(
                pred=pred_for_lookup,
                words=self.dict_words_lookup,
                max_ed=used_ed,
                limit=self.max_ed2,
            )
            if self.ignore_case:
                candidates = expand_case_insensitive_candidates(
                    candidates_folded=candidates,
                    reference_pred=baseline_pred,
                    variants_map=self.dict_variants_map,
                )
            candidate_count = len(candidates)
            if candidate_count > 0:
                best_word, _ = ctc_rescore_candidates(
                    preds_TC=logits_TC.to(self.text_recognizer.device),
                    candidates=candidates,
                    char_list=self.char_list,
                    blank_idx=self.blank_idx,
                    device=self.text_recognizer.device,
                )
                if best_word is not None:
                    uap_pred = best_word

        return {
            'baseline_text': baseline_pred,
            'text': uap_pred,
            'score': rec_result['score'],
            'conf': conf,
            'action': action,
            'used_ed': used_ed,
            'n_low': n_low,
            'margin_min': margin_min,
            'candidate_count': candidate_count,
        }

    def draw_crop_rec_res(self, output_dir, img_crop_list, rec_res):
        os.makedirs(output_dir, exist_ok=True)
        bbox_num = len(img_crop_list)
        for bno in range(bbox_num):
            cv2.imwrite(
                os.path.join(output_dir,
                             f'mg_crop_{bno+self.crop_image_res_index}.jpg'),
                img_crop_list[bno],
            )
        self.crop_image_res_index += bbox_num

    def infer_single_image(self,
                           img_numpy,
                           ori_img,
                           crop_infer=False,
                           rec_batch_num=6,
                           return_mask=False,
                           **kwargs):
        start = time.time()
        if not self.use_detection:
            h, w = ori_img.shape[:2]
            dt_boxes = np.array([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]], dtype=np.float32)
            img_crop_list = [ori_img]
            det_time_cost = 0.0
            det_res = {'mask': None}
        elif crop_infer:
            dt_boxes = self.text_detector.crop_infer(
                img_numpy=img_numpy)[0]['boxes']
            det_time_cost = time.time() - start
            det_res = {'mask': None}
        else:
            det_res = self.text_detector(img_numpy=img_numpy,
                                         return_mask=return_mask,
                                         **kwargs)[0]
            dt_boxes = det_res['boxes']
            det_time_cost = time.time() - start
        # logger.info(dt_boxes)

        if dt_boxes is None:
            return None, None, None

        if self.use_detection:
            img_crop_list = []
            dt_boxes = sorted_boxes(dt_boxes)

            for bno in range(len(dt_boxes)):
                tmp_box = np.array(copy.deepcopy(dt_boxes[bno])).astype(np.float32)
                if self.det_box_type == 'quad':
                    img_crop = get_rotate_crop_image(ori_img, tmp_box)
                else:
                    img_crop = get_minarea_rect_crop(ori_img, tmp_box)
                img_crop_list.append(img_crop)

        start = time.time()
        rec_res = self.text_recognizer(img_numpy_list=img_crop_list,
                                       batch_num=rec_batch_num,
                                       return_raw=True)
        rec_time_cost = time.time() - start

        filter_boxes, filter_rec_res = [], []
        rec_time_cost_sig = 0.0
        for box, rec_result in zip(dt_boxes, rec_res):
            uap_result = self._apply_uap(rec_result)
            text, score = uap_result['text'], uap_result['score']
            rec_time_cost_sig += rec_result['elapse']
            if score >= self.drop_score:
                filter_boxes.append(box)
                filter_rec_res.append(uap_result)

        avg_rec_time_cost = rec_time_cost_sig / len(dt_boxes) if len(
            dt_boxes) > 0 else 0.0
        if return_mask:
            return filter_boxes, filter_rec_res, {
                'time_cost': det_time_cost + rec_time_cost,
                'detection_time': det_time_cost,
                'recognition_time': rec_time_cost,
                'avg_rec_time_cost': avg_rec_time_cost
            }, det_res['mask']

        return filter_boxes, filter_rec_res, {
            'time_cost': det_time_cost + rec_time_cost,
            'detection_time': det_time_cost,
            'recognition_time': rec_time_cost,
            'avg_rec_time_cost': avg_rec_time_cost
        }

    def __call__(self,
                 img_path=None,
                 save_dir='e2e_results/',
                 is_visualize=False,
                 img_numpy=None,
                 rec_batch_num=6,
                 crop_infer=False,
                 return_mask=False,
                 **kwargs):
        """
        img_path: str, optional, default=None
            Path to the directory containing images or the image filename.
        save_dir: str, optional, default='e2e_results/'
            Directory to save prediction and visualization results. Defaults to a subfolder in img_path.
        is_visualize: bool, optional, default=False
            Visualize the results.
        img_numpy: numpy or list[numpy], optional, default=None
            numpy of an image or List of numpy arrays representing images.
        rec_batch_num: int, optional, default=6
            Batch size for text recognition.
        crop_infer: bool, optional, default=False
            Whether to use crop inference.
        """

        if img_numpy is None and img_path is None:
            raise ValueError('img_path and img_numpy cannot be both None.')
        if img_numpy is not None:
            if not isinstance(img_numpy, list):
                img_numpy = [img_numpy]
            results = []
            time_dicts = []
            for index, img in enumerate(img_numpy):
                ori_img = img.copy()
                if return_mask:
                    dt_boxes, rec_res, time_dict, mask = self.infer_single_image(
                        img_numpy=img,
                        ori_img=ori_img,
                        crop_infer=crop_infer,
                        rec_batch_num=rec_batch_num,
                        return_mask=return_mask,
                        **kwargs)
                else:
                    dt_boxes, rec_res, time_dict = self.infer_single_image(
                        img_numpy=img,
                        ori_img=ori_img,
                        crop_infer=crop_infer,
                        rec_batch_num=rec_batch_num,
                        **kwargs)
                if dt_boxes is None:
                    results.append([])
                    time_dicts.append({})
                    continue
                res = [{
                    'transcription': rec_res[i]['text'],
                    'baseline_transcription': rec_res[i]['baseline_text'],
                    'points': np.array(dt_boxes[i]).tolist(),
                    'score': rec_res[i]['score'],
                    'conf': rec_res[i]['conf'],
                    'uap_action': rec_res[i]['action'],
                    'used_ed': rec_res[i]['used_ed'],
                    'n_low': rec_res[i]['n_low'],
                    'margin_min': rec_res[i]['margin_min'],
                    'candidate_count': rec_res[i]['candidate_count'],
                } for i in range(len(dt_boxes))]
                results.append(res)
                time_dicts.append(time_dict)
            if return_mask:
                return results, time_dicts, mask
            return results, time_dicts

        image_file_list = get_image_file_list(img_path)
        save_results = []
        time_dicts_return = []
        font_path = None
        draw_img_save_dir = None
        red_box_save_dir = None
        vis_dirs_ready = False
        for idx, image_file in enumerate(image_file_list):
            img, flag_gif, flag_pdf = check_and_read(image_file)
            if not flag_gif and not flag_pdf:
                img = cv2.imread(image_file)
            if not flag_pdf:
                if img is None:
                    return None
                imgs = [img]
            else:
                imgs = img
            logger.info(
                f'Processing {idx+1}/{len(image_file_list)}: {image_file}')

            res_list = []
            time_dicts = []
            for index, img_numpy in enumerate(imgs):
                ori_img = img_numpy.copy()
                dt_boxes, rec_res, time_dict = self.infer_single_image(
                    img_numpy=img_numpy,
                    ori_img=ori_img,
                    crop_infer=crop_infer,
                    rec_batch_num=rec_batch_num,
                    **kwargs)
                if dt_boxes is None:
                    res_list.append([])
                    time_dicts.append({})
                    continue
                res = [{
                    'transcription': rec_res[i]['text'],
                    'baseline_transcription': rec_res[i]['baseline_text'],
                    'points': np.array(dt_boxes[i]).tolist(),
                    'score': rec_res[i]['score'],
                    'conf': rec_res[i]['conf'],
                    'uap_action': rec_res[i]['action'],
                    'used_ed': rec_res[i]['used_ed'],
                    'n_low': rec_res[i]['n_low'],
                    'margin_min': rec_res[i]['margin_min'],
                    'candidate_count': rec_res[i]['candidate_count'],
                } for i in range(len(dt_boxes))]
                res_list.append(res)
                time_dicts.append(time_dict)

            for index, (res, time_dict) in enumerate(zip(res_list,
                                                         time_dicts)):

                if len(res) > 0:
                    logger.info(f'Results: {res}.')
                    logger.info(f'Time cost: {time_dict}.')
                else:
                    logger.info('No text detected.')

                if len(res_list) > 1:
                    save_pred = (os.path.basename(image_file) + '_' +
                                 str(index) + '\t' +
                                 json.dumps(res, ensure_ascii=False) + '\n')
                else:
                    if len(res) > 0:
                        save_pred = (os.path.basename(image_file) + '\t' +
                                     json.dumps(res, ensure_ascii=False) +
                                     '\n')
                    else:
                        continue
                save_results.append(save_pred)
                time_dicts_return.append(time_dict)

                if is_visualize and len(res) > 0:
                    if not vis_dirs_ready:
                        font_path = self.vis_font_path
                        font_path = check_and_download_font(font_path)
                        os.makedirs(save_dir, exist_ok=True)
                        draw_img_save_dir = os.path.join(
                            save_dir, 'vis_results/')
                        os.makedirs(draw_img_save_dir, exist_ok=True)
                        red_box_save_dir = os.path.join(
                            save_dir, 'det_red_box_results/')
                        os.makedirs(red_box_save_dir, exist_ok=True)
                        logger.info(
                            f'Visualized results will be saved to {draw_img_save_dir}.'
                        )
                        vis_dirs_ready = True
                    dt_boxes = [res[i]['points'] for i in range(len(res))]
                    rec_res = [
                        res[i]['transcription'] for i in range(len(res))
                    ]
                    rec_score = [res[i]['score'] for i in range(len(res))]
                    image = Image.fromarray(
                        cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    boxes = dt_boxes
                    txts = [rec_res[i] for i in range(len(rec_res))]
                    scores = [rec_score[i] for i in range(len(rec_res))]

                    draw_img = draw_ocr_box_txt(
                        image,
                        boxes,
                        txts,
                        scores,
                        drop_score=self.drop_score,
                        font_path=font_path,
                    )
                    if flag_gif:
                        save_file = image_file[:-3] + 'png'
                    elif flag_pdf:
                        save_file = image_file.replace(
                            '.pdf', '_' + str(index) + '.png')
                    else:
                        save_file = image_file
                    cv2.imwrite(
                        os.path.join(draw_img_save_dir,
                                     os.path.basename(save_file)),
                        draw_img[:, :, ::-1],
                    )
                    red_box_img = draw_red_detection_boxes(
                        img,
                        [res[i]['points'] for i in range(len(res))],
                    )
                    cv2.imwrite(
                        os.path.join(red_box_save_dir,
                                     os.path.basename(save_file)),
                        red_box_img,
                    )

        if save_results:
            os.makedirs(save_dir, exist_ok=True)
            with open(os.path.join(save_dir, 'system_results.txt'),
                      'w',
                      encoding='utf-8') as f:
                f.writelines(save_results)
            logger.info(
                f"Results saved to {os.path.join(save_dir, 'system_results.txt')}."
            )
            if is_visualize:
                logger.info(
                    f'Visualized results saved to {draw_img_save_dir}.')
                logger.info(
                    f'Red detection-box images saved to {red_box_save_dir}.')
            return save_results, time_dicts_return
        else:
            logger.info('No text detected.')
            return None, None


def run_roi_json_update(text_sys,
                        image_path,
                        json_path,
                        rois,
                        output_json,
                        save_dir,
                        is_visualize=False,
                        vis_font_path=None,
                        select_mode='center',
                        rec_batch_num=6,
                        crop_infer=False,
                        **kwargs):
    if not rois:
        raise ValueError('--roi is required in JSON update mode.')

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')

    with open(json_path, 'r', encoding='utf-8') as file_obj:
        data = json.load(file_obj)
    content = data.get('content')
    has_content = isinstance(content, list)
    if content is None:
        content = []
    elif not has_content:
        raise ValueError("Input JSON field 'content' must be a list when present.")

    removed_content = []
    roi_flags = []
    for item in content:
        if 'box' not in item:
            roi_flags.append(False)
            continue
        try:
            item_box = normalize_json_box(item['box'])
        except Exception:
            roi_flags.append(False)
            continue
        if box_in_rois(item_box, rois, mode=select_mode):
            removed_content.append(item)
            roi_flags.append(True)
        else:
            roi_flags.append(False)

    new_items = []
    all_results = []
    time_dicts = []
    image_h, image_w = img.shape[:2]
    for roi in rois:
        x1, y1, x2, y2 = roi
        x1 = max(0, min(image_w, x1))
        x2 = max(0, min(image_w, x2))
        y1 = max(0, min(image_h, y1))
        y2 = max(0, min(image_h, y2))
        if x2 <= x1 or y2 <= y1:
            continue

        crop = img[y1:y2, x1:x2].copy()
        results, roi_time_dicts = text_sys(
            img_numpy=crop,
            rec_batch_num=rec_batch_num,
            crop_infer=crop_infer,
            **kwargs,
        )
        roi_results = results[0] if results else []
        if roi_time_dicts:
            time_dicts.append(roi_time_dicts[0])

        for result in roi_results:
            global_points = offset_points(result['points'], x1, y1)
            box = points_to_box(global_points)
            new_item = {
                'text': result['transcription'],
                'box': box,
                'points': global_points,
                'score': result['score'],
                'uap': {
                    'baseline_text': result['baseline_transcription'],
                    'conf': result['conf'],
                    'action': result['uap_action'],
                    'used_ed': result['used_ed'],
                    'n_low': result['n_low'],
                    'margin_min': result['margin_min'],
                    'candidate_count': result['candidate_count'],
                    'roi': roi,
                },
            }
            new_items.append(new_item)
            all_results.append({
                'transcription': result['transcription'],
                'baseline_transcription': result['baseline_transcription'],
                'points': global_points,
                'score': result['score'],
                'conf': result['conf'],
                'uap_action': result['uap_action'],
                'used_ed': result['used_ed'],
                'n_low': result['n_low'],
                'margin_min': result['margin_min'],
                'candidate_count': result['candidate_count'],
            })

    if has_content:
        merged_content = []
        inserted_new_items = False
        for item, is_roi_item in zip(content, roi_flags):
            if is_roi_item:
                if not inserted_new_items:
                    merged_content.extend(new_items)
                    inserted_new_items = True
                continue
            merged_content.append(item)
        if not inserted_new_items:
            merged_content.extend(new_items)

        data['content'] = merged_content
    else:
        data['uap_content'] = new_items
        data['uap_results'] = all_results
        if isinstance(data.get('crops'), list):
            image_name = os.path.basename(image_path)
            for crop_info in data['crops']:
                if crop_info.get('file') == image_name or os.path.basename(crop_info.get('path', '')) == image_name:
                    crop_info['uap_content'] = new_items
                    crop_info['uap_results'] = all_results
                    break

    os.makedirs(save_dir, exist_ok=True)
    if output_json is None:
        output_json = os.path.join(save_dir, Path(json_path).stem + '_roi_uap.json')
    with open(output_json, 'w', encoding='utf-8') as file_obj:
        json.dump(data, file_obj, ensure_ascii=False, indent=2)

    system_results_path = os.path.join(save_dir, 'roi_system_results.txt')
    with open(system_results_path, 'w', encoding='utf-8') as file_obj:
        file_obj.write(
            os.path.basename(image_path) + '\t' +
            json.dumps(all_results, ensure_ascii=False) + '\n'
        )

    vis_path = None
    red_box_path = None
    if is_visualize:
        font_path = check_and_download_font(vis_font_path)
        vis_dir = os.path.join(save_dir, 'vis_results')
        red_dir = os.path.join(save_dir, 'det_red_box_results')
        os.makedirs(vis_dir, exist_ok=True)
        os.makedirs(red_dir, exist_ok=True)

        image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        boxes = [result['points'] for result in all_results]
        txts = [result['transcription'] for result in all_results]
        scores = [result['score'] for result in all_results]
        draw_img = draw_ocr_box_txt(
            image,
            boxes,
            txts,
            scores,
            drop_score=text_sys.drop_score,
            font_path=font_path,
        )
        vis_path = os.path.join(vis_dir, os.path.basename(image_path))
        cv2.imwrite(vis_path, draw_img[:, :, ::-1])

        red_box_img = img.copy()
        for rx1, ry1, rx2, ry2 in rois:
            cv2.rectangle(red_box_img, (rx1, ry1), (rx2, ry2), (255, 0, 0), 5)
        if boxes:
            red_box_img = draw_red_detection_boxes(red_box_img, boxes)
        red_box_path = os.path.join(red_dir, os.path.basename(image_path))
        cv2.imwrite(red_box_path, red_box_img)

    logger.info(f'ROI JSON update saved to {output_json}')
    logger.info(f'ROI system results saved to {system_results_path}')
    logger.info(f'Removed JSON items: {len(removed_content)}')
    logger.info(f'Added UAP items: {len(new_items)}')
    if vis_path:
        logger.info(f'Visualized ROI result saved to {vis_path}')
    if red_box_path:
        logger.info(f'ROI/detection box image saved to {red_box_path}')

    return {
        'output_json': output_json,
        'system_results': system_results_path,
        'vis_path': vis_path,
        'red_box_path': red_box_path,
        'removed_count': len(removed_content),
        'added_count': len(new_items),
        'time_dicts': time_dicts,
    }


def run_roi_json_update_batch(text_sys,
                              image_dir,
                              json_dir,
                              rois,
                              output_json_dir,
                              save_dir,
                              is_visualize=False,
                              vis_font_path=None,
                              select_mode='center',
                              rec_batch_num=6,
                              crop_infer=False,
                              **kwargs):
    image_files = get_image_file_list(image_dir)
    if not image_files:
        raise FileNotFoundError(f'No image files found in: {image_dir}')

    json_dir = resolve_json_dir(json_dir, image_dir)
    if not json_dir.exists() or not json_dir.is_dir():
        raise FileNotFoundError(f'JSON directory not found: {json_dir}')

    batch_results = []
    for image_file in image_files:
        json_file = find_matching_json(image_file, json_dir)
        item_save_dir = str(Path(save_dir) / Path(image_file).stem)
        output_json = str(
            Path(item_save_dir) / f'{Path(json_file).stem}_uap.json'
        )
        logger.info(
            f'Processing image={image_file}, json={json_file}, output={output_json}'
        )
        result = run_roi_json_update(
            text_sys=text_sys,
            image_path=image_file,
            json_path=str(json_file),
            rois=rois,
            output_json=output_json,
            save_dir=item_save_dir,
            is_visualize=is_visualize,
            vis_font_path=vis_font_path,
            select_mode=select_mode,
            rec_batch_num=rec_batch_num,
            crop_infer=crop_infer,
            **kwargs,
        )
        batch_results.append(result)

    logger.info(f'Batch ROI JSON update finished: {len(batch_results)} files.')
    return batch_results


def main():
    parser = argparse.ArgumentParser(description='OpenOCR system')
    parser.add_argument('--input_dir',
                        type=str,
                        default=DEFAULT_RUN_CONFIG.get('input_dir'),
                        help='Directory containing the image file(s) and matching JSON file(s).')
    parser.add_argument(
        '--img_path',
        type=str,
        default=DEFAULT_RUN_CONFIG.get('img_path'),
        help='Path to the directory containing images or the image filename.')
    parser.add_argument('--json_path',
                        type=str,
                        default=DEFAULT_RUN_CONFIG.get('json_path'),
                        help='Input JSON path. If provided, ROI JSON update mode is used.')
    parser.add_argument('--output_json',
                        type=str,
                        default=DEFAULT_RUN_CONFIG.get('output_json'),
                        help='Output JSON path for ROI JSON update mode.')
    parser.add_argument('--roi',
                        type=parse_roi,
                        action='append',
                        default=None,
                        help='ROI x1,y1,x2,y2. Detection runs only inside this region. Can be repeated.')
    parser.add_argument('--json_select_mode',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['json_select_mode'],
                        choices=['center', 'full', 'intersect'],
                        help='How existing JSON boxes are selected for replacement by ROI.')
    parser.add_argument(
        '--mode',
        type=str,
        default='mobile',
        help="Mode of the OCR system, e.g., 'mobile' or 'server'.")
    parser.add_argument(
        '--backend',
        type=str,
        default='torch',
        help="Backend of the OCR system, e.g., 'torch' or 'onnx'.")
    parser.add_argument('--onnx_det_model_path',
                        type=str,
                        default=None,
                        help='Path to the ONNX model for text detection.')
    parser.add_argument('--det_checkpoint',
                        type=str,
                        default=None,
                        help='Path to the detection checkpoint. If omitted, the default detector weight is used/downloaded.')
    parser.add_argument('--det_algorithm',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['det_algorithm'],
                        choices=['db', 'craft'],
                        help="Text detector to use: 'db' for OpenOCR DBNet or 'craft' for EasyOCR CRAFT.")
    parser.add_argument('--craft_model_path',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['craft_model_path'],
                        help='Path to craft_mlt_25k.pth when --det_algorithm craft is used.')
    parser.add_argument('--craft_canvas_size',
                        type=int,
                        default=2560,
                        help='CRAFT canvas size.')
    parser.add_argument('--craft_mag_ratio',
                        type=float,
                        default=1.0,
                        help='CRAFT magnification ratio.')
    parser.add_argument('--craft_text_threshold',
                        type=float,
                        default=0.7,
                        help='CRAFT text score threshold.')
    parser.add_argument('--craft_link_threshold',
                        type=float,
                        default=0.4,
                        help='CRAFT link score threshold.')
    parser.add_argument('--craft_low_text',
                        type=float,
                        default=0.4,
                        help='CRAFT low text threshold.')
    parser.add_argument('--craft_min_size',
                        type=int,
                        default=10,
                        help='Minimum connected-component area kept by CRAFT postprocess. Lower values can recover tiny/weak text but increase false positives.')
    parser.add_argument('--craft_poly',
                        action='store_true',
                        default=False,
                        help='Use CRAFT polygon output before converting to quadrilateral boxes.')
    parser.add_argument('--rec_config',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['rec_config'],
                        help='Path to the recognition YAML config.')
    parser.add_argument('--rec_checkpoint',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['rec_checkpoint'],
                        help='Path to the recognition checkpoint.')
    parser.add_argument('--dict_path',
                        type=str,
                        default=DEFAULT_RUN_CONFIG['dict_path'],
                        help='Path to the UAP word dictionary.')
    parser.add_argument(
        '--save_dir',
        type=str,
        default=DEFAULT_RUN_CONFIG['save_dir'],
        help='Directory to save prediction and visualization results. \
            Defaults to ./e2e_results/.')
    parser.add_argument('--is_vis',
                        action='store_true',
                        default=DEFAULT_RUN_CONFIG['is_vis'],
                        help='Visualize the results.')
    parser.add_argument('--no_vis',
                        dest='is_vis',
                        action='store_false',
                        help='Disable visualization output.')
    parser.add_argument('--vis_font_path',
                        type=str,
                        default=None,
                        help='Font path for visualization text. Defaults to a Korean-capable system font when available.')
    parser.add_argument('--drop_score',
                        type=float,
                        default=0.5,
                        help='Score threshold for text recognition.')
    parser.add_argument('--rec_batch_num',
                        type=int,
                        default=6,
                        help='Recognition batch size.')
    parser.add_argument('--crop_infer',
                        action='store_true',
                        default=False,
                        help='Use detector crop inference if supported.')
    parser.add_argument('--use_det',
                        dest='use_detection',
                        action='store_true',
                        help='Enable text detection before recognition.')
    parser.add_argument('--no_det',
                        dest='use_detection',
                        action='store_false',
                        help='Disable detection and treat each input image as one already-cropped word/line image.')
    parser.set_defaults(use_detection=True)
    parser.add_argument('--use_gpu',
                        type=str,
                        default='auto',
                        choices=['auto', 'true', 'false'],
                        help='GPU usage strategy: auto (detect automatically), true (force GPU), false (force CPU)')
    parser.add_argument('--case_safe', dest='case_safe', action='store_true')
    parser.add_argument('--no_case_safe', dest='case_safe', action='store_false')
    parser.set_defaults(case_safe=False)
    parser.add_argument('--ignore_case', dest='ignore_case', action='store_true')
    parser.add_argument('--no_ignore_case', dest='ignore_case', action='store_false')
    parser.set_defaults(ignore_case=False)
    parser.add_argument('--nlow_th', type=float, default=0.92)
    parser.add_argument('--margin_th_l4', type=float, default=0.05)
    parser.add_argument('--margin_th_l8', type=float, default=0.03)
    parser.add_argument('--margin_th_l9', type=float, default=0.02)
    parser.add_argument('--max_ed2', type=int, default=5000)
    args = parser.parse_args()
    if args.roi is None:
        args.roi = [roi[:] for roi in DEFAULT_RUN_CONFIG['rois']]

    img_path = args.input_dir if args.input_dir is not None else args.img_path
    json_input_path = args.input_dir if args.input_dir is not None else args.json_path
    mode = args.mode
    backend = args.backend
    onnx_det_model_path = args.onnx_det_model_path
    det_checkpoint = args.det_checkpoint
    rec_config = args.rec_config
    rec_checkpoint = args.rec_checkpoint
    dict_path = args.dict_path
    save_dir = args.save_dir
    is_visualize = args.is_vis
    drop_score = args.drop_score
    use_gpu = args.use_gpu

    text_sys = OpenOCRE2E(mode=mode,
                       backend=backend,
                       onnx_det_model_path=onnx_det_model_path,
                       det_checkpoint_path=det_checkpoint,
                       rec_config_path=rec_config,
                       rec_checkpoint_path=rec_checkpoint,
                       dict_path=dict_path,
                       drop_score=drop_score,
                       det_box_type='quad',
                       use_detection=args.use_detection,
                       det_algorithm=args.det_algorithm,
                       craft_model_path=args.craft_model_path,
                       craft_canvas_size=args.craft_canvas_size,
                       craft_mag_ratio=args.craft_mag_ratio,
                       craft_text_threshold=args.craft_text_threshold,
                       craft_link_threshold=args.craft_link_threshold,
                       craft_low_text=args.craft_low_text,
                       craft_min_size=args.craft_min_size,
                       craft_poly=args.craft_poly,
                       vis_font_path=args.vis_font_path,
                       use_gpu=use_gpu,
                       case_safe=args.case_safe,
                       ignore_case=args.ignore_case,
                       nlow_th=args.nlow_th,
                       margin_th_l4=args.margin_th_l4,
                       margin_th_l8=args.margin_th_l8,
                       margin_th_l9=args.margin_th_l9,
                       max_ed2=args.max_ed2)  # det_box_type: 'quad' or 'poly'
    if json_input_path is not None:
        json_path = resolve_json_dir(json_input_path, img_path)
        if Path(img_path).is_dir() or Path(json_path).is_dir():
            run_roi_json_update_batch(
                text_sys=text_sys,
                image_dir=img_path,
                json_dir=json_path,
                rois=args.roi,
                output_json_dir=args.output_json,
                save_dir=save_dir,
                is_visualize=is_visualize,
                vis_font_path=args.vis_font_path,
                select_mode=args.json_select_mode,
                rec_batch_num=args.rec_batch_num,
                crop_infer=args.crop_infer,
                craft_canvas_size=args.craft_canvas_size,
                craft_mag_ratio=args.craft_mag_ratio,
                craft_text_threshold=args.craft_text_threshold,
                craft_link_threshold=args.craft_link_threshold,
                craft_low_text=args.craft_low_text,
                craft_min_size=args.craft_min_size,
                craft_poly=args.craft_poly,
            )
        else:
            run_roi_json_update(
                text_sys=text_sys,
                image_path=img_path,
                json_path=json_input_path,
                rois=args.roi,
                output_json=args.output_json,
                save_dir=save_dir,
                is_visualize=is_visualize,
                vis_font_path=args.vis_font_path,
                select_mode=args.json_select_mode,
                rec_batch_num=args.rec_batch_num,
                crop_infer=args.crop_infer,
                craft_canvas_size=args.craft_canvas_size,
                craft_mag_ratio=args.craft_mag_ratio,
                craft_text_threshold=args.craft_text_threshold,
                craft_link_threshold=args.craft_link_threshold,
                craft_low_text=args.craft_low_text,
                craft_min_size=args.craft_min_size,
                craft_poly=args.craft_poly,
            )
    else:
        text_sys(img_path=img_path, save_dir=save_dir, is_visualize=is_visualize)


if __name__ == '__main__':
    main()
