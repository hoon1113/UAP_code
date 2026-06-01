# tools/eval_svtrv2_uap.py
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import time
import copy
import argparse
from datetime import datetime

import yaml
import numpy as np
import torch

# OpenOCR 내부 모듈
from tools.infer_rec import OpenRecognizer
# from tools.engine import Config

from tools.uap_utils import (
    load_word_dictionary,
    build_case_insensitive_lexicon,
    load_gt_file,
    calc_cer,
    ctc_greedy_decode,
    collapse_ctc_best,
    route_uap,
    generate_candidates,
    expand_case_insensitive_candidates,
    ctc_rescore_candidates,
    custom_mean,
)


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


class UAPRecognizer(OpenRecognizer):
    """
    OpenOCR의 OpenRecognizer를 상속해서
    기존 문자열 결과뿐 아니라 raw CTC logits도 함께 얻기 위한 클래스.
    """

    def __call__(self,
                 img_path=None,
                 img_numpy_list=None,
                 img_numpy=None,
                 batch_num=1,
                 return_raw=False):

        if img_numpy is not None:
            img_numpy_list = [img_numpy]
            num_img = 1
        elif img_path is not None:
            from tools.utils.utility import get_image_file_list
            img_path = get_image_file_list(img_path)
            num_img = len(img_path)
        elif img_numpy_list is not None:
            num_img = len(img_numpy_list)
        else:
            raise Exception("No input image path or numpy array.")

        if return_raw and self.cfg['Architecture']['Decoder']['name'] != 'CTCDecoder':
            raise NotImplementedError("return_raw is only supported for CTCDecoder models.")

        results = []

        for start_idx in range(0, num_img, batch_num):
            batch_data = []
            batch_others = []
            batch_file_names = []
            max_width, max_height = 0, 0

            for img_idx in range(start_idx, min(start_idx + batch_num, num_img)):
                if img_numpy_list is not None:
                    img = img_numpy_list[img_idx]
                    data = {'image': img}
                elif img_path is not None:
                    file_name = img_path[img_idx]
                    with open(file_name, 'rb') as f:
                        img = f.read()
                    data = {'image': img}
                    data = self.transform(data, self.ops[:1])
                    batch_file_names.append(file_name)

                batch = self.transform(data, self.ops[1:])

                others = None
                if self.cfg['Architecture']['algorithm'] in ['SAR', 'RobustScanner']:
                    valid_ratio = np.expand_dims(batch[-1], axis=0)
                    batch_others.append(valid_ratio)

                resized_image = batch[0]
                h, w = resized_image.shape[-2:]
                max_width = max(max_width, w)
                max_height = max(max_height, h)
                batch_data.append(batch[0])

            padded_batch_data = []
            for resized_image in batch_data:
                padded_image = np.zeros([1, 3, max_height, max_width], dtype=np.float32)
                h, w = resized_image.shape[-2:]
                padded_image[:, :, :h, :w] = resized_image
                padded_batch_data.append(padded_image)

            if batch_others:
                others = np.concatenate(batch_others, axis=0)
            else:
                others = None

            images = np.concatenate(padded_batch_data, axis=0)
            images = torch.from_numpy(images).to(device=self.device)

            with torch.no_grad():
                t_start = time.time()
                if return_raw:
                    logits = self.model(images, data={'return_logits': True})
                    probs = torch.softmax(logits, dim=-1)
                else:
                    logits = None
                    probs = self.model(images, others)
                t_cost = time.time() - t_start

            post_results = self.post_process_class(probs)

            for i, post_result in enumerate(post_results):
                info = {
                    'text': post_result[0],
                    'score': post_result[1],
                    'elapse': t_cost,
                }

                if img_path is not None:
                    info['file'] = batch_file_names[i]

                if return_raw:
                    info['raw_preds'] = logits[i].detach().cpu()  # [T, C] raw logits
                    info['probs'] = probs[i].detach().cpu()       # [T, C] softmax probs

                results.append(info)

        return results


def load_char_list_from_postprocess(post_process_class):
    """
    CTCLabelDecode 내부 character 목록을 꺼냄.
    OpenOCR postprocess 클래스에 character 속성이 있다고 가정.
    """
    if not hasattr(post_process_class, "character"):
        raise AttributeError("post_process_class에 character 속성이 없습니다.")

    chars = post_process_class.character

    if isinstance(chars, (list, tuple)):
        return list(chars)

    raise TypeError("post_process_class.character 형식을 확인하세요.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "--c", type=str, required=True, help="yaml config path")
    parser.add_argument("--gt_path", type=str, required=True, help="GT txt path")
    parser.add_argument("--dict_path", type=str, required=True, help="UAP word dictionary path")
    parser.add_argument("--image_dir", type=str, required=True, help="image directory")
    parser.add_argument("--checkpoint", type=str, required=True, help="trained model path")
    parser.add_argument("--save_dir", type=str, default="./output/uap_eval", help="save directory")

    parser.add_argument("--nlow_th", type=float, default=0.92)
    parser.add_argument("--margin_th_l4", type=float, default=0.05)
    parser.add_argument("--margin_th_l8", type=float, default=0.03)
    parser.add_argument("--margin_th_l9", type=float, default=0.02)
    parser.add_argument("--case_safe", dest="case_safe", action="store_true",
                        help="skip UAP rescoring on uppercase / punctuation-sensitive tokens")
    parser.add_argument("--no_case_safe", dest="case_safe", action="store_false",
                        help="disable case-safe routing guard")
    parser.set_defaults(case_safe=False)
    parser.add_argument("--ignore_case", dest="ignore_case", action="store_true",
                        help="run UAP lexicon lookup / candidate generation case-insensitively")
    parser.add_argument("--no_ignore_case", dest="ignore_case", action="store_false",
                        help="run UAP lexicon lookup / candidate generation case-sensitively")
    parser.set_defaults(ignore_case=False)

    parser.add_argument("--max_ed2", type=int, default=5000, help="max candidate count")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.save_dir, f"svtrv2_uap_eval_{timestamp}.txt")
    csv_path = os.path.join(args.save_dir, f"svtrv2_uap_eval_{timestamp}.tsv")

    original_stdout = sys.stdout
    log_file = open(log_path, "w", encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)

    print("=" * 80)
    print("[INFO] SVTRv2 + UAP Evaluation")
    print(f"[INFO] config     : {args.config}")
    print(f"[INFO] gt_path    : {args.gt_path}")
    print(f"[INFO] dict_path  : {args.dict_path}")
    print(f"[INFO] image_dir  : {args.image_dir}")
    print(f"[INFO] checkpoint : {args.checkpoint}")
    print(f"[INFO] save_dir   : {args.save_dir}")
    print(f"[INFO] case_safe  : {args.case_safe}")
    print(f"[INFO] ignore_case: {args.ignore_case}")
    print(f"[INFO] nlow_th    : {args.nlow_th}")
    print(f"[INFO] margin_l4  : {args.margin_th_l4}")
    print(f"[INFO] margin_l8  : {args.margin_th_l8}")
    print(f"[INFO] margin_l9  : {args.margin_th_l9}")
    print("=" * 80)

    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    if "Global" not in cfg:
        cfg["Global"] = {}
    cfg["Global"]["pretrained_model"] = args.checkpoint

    recognizer = UAPRecognizer(config=cfg)
    char_list = load_char_list_from_postprocess(recognizer.post_process_class)

    # blank index는 일반 CTC 설정 기준으로 0 가정
    blank_idx = 0

    gt_dict = load_gt_file(args.gt_path)
    dict_words, dict_set = load_word_dictionary(args.dict_path)
    if args.ignore_case:
        dict_words_lookup, dict_set_lookup, dict_variants_map = build_case_insensitive_lexicon(dict_words)
    else:
        dict_words_lookup = dict_words
        dict_set_lookup = dict_set
        dict_variants_map = {}

    print(f"[INFO] char_list size : {len(char_list)}")
    print(f"[INFO] dict words     : {len(dict_words)}")
    if args.ignore_case:
        print(f"[INFO] dict lookup    : {len(dict_words_lookup)} case-folded entries")
    print(f"[INFO] gt samples     : {len(gt_dict)}")
    print("=" * 80)

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    total_baseline_cer = 0.0
    total_uap_cer = 0.0
    total_samples = 0

    with open(csv_path, "w", encoding="utf-8") as fout:
        fout.write("file\tgt\tbaseline_pred\tuap_pred\tbaseline_cer\tuap_cer\tn_low\tmargin_min\tconf\n")

        for filename in sorted(os.listdir(args.image_dir)):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in image_exts:
                continue

            if filename not in gt_dict:
                print(f"[SKIP] GT 없음: {filename}")
                continue

            image_path = os.path.join(args.image_dir, filename)
            result = recognizer(img_path=image_path, return_raw=True, batch_num=1)[0]
            logits_TC = result["raw_preds"]  # [T, C] raw CTC logits
            probs_TC = result["probs"]       # [T, C] softmax(logits)

            values_t, indices_t = probs_TC.max(dim=-1)
            values_t = values_t.cpu().numpy()
            indices_t = indices_t.cpu().numpy()
            probs_tC = probs_TC.cpu().numpy()

            # baseline greedy decode
            baseline_pred = ctc_greedy_decode(indices_t, char_list, blank_idx=blank_idx)

            # UAP용 collapsed confidence / margin
            char_probs, char_margins = collapse_ctc_best(
                values_t=values_t,
                indices_t=indices_t,
                probs_tC=probs_tC,
                blank_idx=blank_idx
            )

            conf = custom_mean(char_probs)
            pred_for_lookup = baseline_pred.lower() if args.ignore_case else baseline_pred

            action, used_ed, n_low, margin_min = route_uap(
                pred=pred_for_lookup,
                char_probs=char_probs,
                char_margins=char_margins,
                dict_set=dict_set_lookup,
                case_safe=args.case_safe,
                nlow_th=args.nlow_th,
                margin_th_l4=args.margin_th_l4,
                margin_th_l8=args.margin_th_l8,
                margin_th_l9=args.margin_th_l9
            )

            uap_pred = baseline_pred

            if action == "RESCORE":
                candidates = generate_candidates(
                    pred=pred_for_lookup,
                    words=dict_words_lookup,
                    max_ed=used_ed,
                    limit=args.max_ed2
                )
                if args.ignore_case:
                    candidates = expand_case_insensitive_candidates(
                        candidates_folded=candidates,
                        reference_pred=baseline_pred,
                        variants_map=dict_variants_map
                    )

                if len(candidates) > 0:
                    best_word, best_score = ctc_rescore_candidates(
                        preds_TC=logits_TC.to(recognizer.device),
                        candidates=candidates,
                        char_list=char_list,
                        blank_idx=blank_idx,
                        device=recognizer.device
                    )
                    if best_word is not None:
                        uap_pred = best_word

            gt_text = gt_dict[filename]
            baseline_cer = calc_cer(baseline_pred, gt_text)
            uap_cer = calc_cer(uap_pred, gt_text)

            total_baseline_cer += baseline_cer
            total_uap_cer += uap_cer
            total_samples += 1

            print(f"[{filename}]")
            print(f" GT           : {gt_text}")
            print(f" BASELINE     : {baseline_pred}")
            print(f" UAP          : {uap_pred}")
            print(f" action       : {action}")
            print(f" used_ed      : {used_ed}")
            print(f" n_low        : {n_low}")
            print(f" margin_min   : {margin_min:.4f}")
            print(f" conf         : {conf:.6f}")
            print(f" baseline CER : {baseline_cer:.4f}")
            print(f" uap CER      : {uap_cer:.4f}")
            print("-" * 80)

            fout.write(
                f"{filename}\t{gt_text}\t{baseline_pred}\t{uap_pred}\t"
                f"{baseline_cer:.6f}\t{uap_cer:.6f}\t{n_low}\t{margin_min:.6f}\t{conf:.6f}\n"
            )

    avg_baseline_cer = total_baseline_cer / total_samples if total_samples > 0 else 0.0
    avg_uap_cer = total_uap_cer / total_samples if total_samples > 0 else 0.0

    print("=" * 80)
    print("[RESULT]")
    print(f"Samples            : {total_samples}")
    print(f"Average baseline   : {avg_baseline_cer:.4f}")
    print(f"Average UAP        : {avg_uap_cer:.4f}")
    print(f"CER improvement    : {avg_baseline_cer - avg_uap_cer:.4f}")
    print(f"TSV saved to       : {csv_path}")
    print("=" * 80)

    sys.stdout = original_stdout
    log_file.close()


if __name__ == "__main__":
    main()
