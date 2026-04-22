import argparse
import itertools
import json
import os
import random
import math
import re
import time
from functools import partial

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from tqdm import tqdm

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from models.drivelmmo1.src import InternVLChatModel, InternLM2Tokenizer
from models.drivelmmo1.src.pruning import VISUAL_PRUNING_MODES, VisualPruningConfig


def _load_progress_items(progress_path):
    if not os.path.exists(progress_path):
        return []
    items = []
    with open(progress_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def _append_progress_item(progress_path, item):
    with open(progress_path, 'a') as f:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')
        f.flush()

def split_model(model_name):
    device_map = {}
    world_size = torch.cuda.device_count()
    num_layers = {
        'InternVL2_5-1B': 24, 'InternVL2_5-2B': 24, 'InternVL2_5-4B': 32, 'InternVL2_5-8B': 32,
        'InternVL2_5-26B': 48, 'InternVL2_5-38B': 60, 'InternVL2_5-78B': 80}[model_name]
    # Since the first GPU will be used for ViT, treat it as half a GPU.
    num_layers_per_gpu = math.ceil(num_layers / (world_size - 0.5))
    num_layers_per_gpu = [num_layers_per_gpu] * world_size
    num_layers_per_gpu[0] = math.ceil(num_layers_per_gpu[0] * 0.5)
    layer_cnt = 0
    for i, num_layer in enumerate(num_layers_per_gpu):
        for j in range(num_layer):
            device_map[f'language_model.base_model.model.model.layers.{layer_cnt}'] = i
            layer_cnt += 1
    device_map['vision_model'] = 0
    device_map['mlp1'] = 0
    device_map['language_model.base_model.model.model.tok_embeddings'] = 0
    device_map['language_model.base_model.model.model.embed_tokens'] = 0
    device_map['language_model.base_model.model.model.rotary_emb'] = 0
    device_map['language_model.base_model.model.output'] = 0
    device_map['language_model.base_model.model.model.norm'] = 0
    device_map['language_model.base_model.model.lm_head'] = 0
    device_map[f'language_model.base_model.model.model.layers.{num_layers - 1}'] = 0

    return device_map

def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio

def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
        i * j <= max_num and i * j >= min_num)
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size
        )
        # split the image
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images

def expand2square(pil_img, background_color):
    width, height = pil_img.size
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result


def split_stitched_sixview(image):
    width, height = image.size
    cell_width = width // 3
    cell_height = height // 2
    cells = []
    for row in range(2):
        for col in range(3):
            cells.append(
                image.crop(
                    (
                        col * cell_width,
                        row * cell_height,
                        (col + 1) * cell_width,
                        (row + 1) * cell_height,
                    )
                )
            )
    return cells

def build_transform(is_train, input_size, pad2square=False, normalize_type='imagenet'):
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)
    MEAN, STD = IMAGENET_MEAN, IMAGENET_STD    
    if pad2square is False:  # now we use this transform function by default
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])
    else:
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Lambda(lambda img: expand2square(img, tuple(int(x * 255) for x in MEAN))),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])

    return transform

def load_model_and_tokenizer(weights_path="./models/drivelmmo1/weights"):
    device_map = split_model('InternVL2_5-8B')
    model = InternVLChatModel.from_pretrained(
        weights_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        device_map=device_map).eval()

    tokenizer = InternLM2Tokenizer.from_pretrained(weights_path, use_fast=False)
    return model, tokenizer

ds_collections = {
    'DriveLMMo1': {
        'root': './datasets/drivelmmo1/annotations/DriveLMMo1_TEST.jsonl',
        'max_new_tokens': 2000,
        'min_new_tokens': 1,
        'split': 'validation',
        'image_root': './datasets/drivelmmo1/images/multiview_val'
    }
}


def collate_fn(batches, tokenizer):
    pixel_values = torch.cat([_['pixel_values'] for _ in batches], dim=0)
    questions = [_['question'] for _ in batches]
    answers = [_['answer'] for _ in batches]
    data_ids = [_['data_id'] for _ in batches]
    image_files = [_['image_file'] for _ in batches]
    return pixel_values, questions, answers, data_ids, image_files


class DriveLMMo1Dataset(torch.utils.data.Dataset):

    def __init__(self, root, split, prompt, image_path, point_path=None, input_size=224, dynamic_image_size=False,
                 use_thumbnail=False, max_num=6, limit=None, paper_sixview_tiles=False):
        with open(root, 'r') as f:
            self.data = [json.loads(line) for line in f.readlines()]
            # data_val = json.load(f)
        if limit is not None:
            self.data = self.data[:limit]
        # merge all dataset
        # self.data = concatenate_datasets(sub_dataset_list)
        self.prompt = prompt
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.paper_sixview_tiles = paper_sixview_tiles
        self.transform = build_transform(is_train=False, input_size=input_size)
        self.image_path = image_path
        self.point_path = point_path

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        data = self.data[idx]
        data_id = data['id']
        question = data['conversations'][0]['value'].strip()
        
        image_file = os.path.join(self.image_path, data['image'])
        image = Image.open(image_file).convert('RGB')
        answer = data['conversations'][1]['value'].strip()

        if self.paper_sixview_tiles:
            images = split_stitched_sixview(image)
        elif self.dynamic_image_size:
            pil_image = dynamic_preprocess(image, image_size=self.input_size,
                                           use_thumbnail=self.use_thumbnail,
                                           max_num=self.max_num)
            images = pil_image
        else:
            images = [image]
        pixel_values = [self.transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        
        return {
            'question': self.prompt+'\n<image>\n'+question,
            'pixel_values': pixel_values,
            'answer': answer,
            'data_id': data_id,
            'image_file': image_file,
        }


class InferenceSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, size):
        self._size = int(size)
        assert size > 0
        self._rank = torch.distributed.get_rank()
        self._world_size = torch.distributed.get_world_size()
        self._local_indices = self._get_local_indices(size, self._world_size, self._rank)

    @staticmethod
    def _get_local_indices(total_size, world_size, rank):
        shard_size = total_size // world_size
        left = total_size % world_size
        shard_sizes = [shard_size + int(r < left) for r in range(world_size)]

        begin = sum(shard_sizes[:rank])
        end = min(sum(shard_sizes[:rank + 1]), total_size)
        return range(begin, end)

    def __iter__(self):
        yield from self._local_indices

    def __len__(self):
        return len(self._local_indices)


def evaluate_chat_model():
    random.seed(args.seed)
    prompt = "When answering the question based on the provided image, follow a structured and logical reasoning process. Organize your response using the format, ensuring each step builds upon the previous one and clearly explains how the image(s) contribute to the solution. Your answer should be structured as Reasoning Steps: (step by step reasoning) Final Answer: (final answer) \n Question: "
    pruning_config = VisualPruningConfig(
        mode=args.visual_pruning_mode,
        fixed_keep_ratio=args.visual_keep_ratio,
        min_keep_ratio=args.probe_min_keep_ratio,
        max_keep_ratio=args.probe_max_keep_ratio,
        target_tokens_after=args.prune_target_tokens_after,
        budget_center=args.probe_budget_center,
        budget_scale=args.probe_budget_scale,
        relevance_temp=args.probe_relevance_temp,
        view_relevance_temp=args.prune_view_relevance_temp,
        min_tokens_per_patch=args.prune_min_tokens_per_patch,
        selector_mode=args.prune_selector_mode,
        farway_seed_ratio=args.prune_farway_seed_ratio,
    )
    for ds_name in args.datasets:
        progress_path = os.path.join(args.out_dir, f'{ds_name}_progress.jsonl')
        latest_output_path = os.path.join(args.out_dir, f'{ds_name}_latest.json')
        resumed_items = []
        completed_ids = set()
        if args.resume:
            if torch.distributed.get_world_size() != 1:
                raise ValueError('--resume currently supports world_size=1 only.')
            resumed_items = _load_progress_items(progress_path)
            completed_ids = {item['id'] for item in resumed_items}
            if torch.distributed.get_rank() == 0:
                print(
                    f'[resume] loaded {len(resumed_items)} completed items from {progress_path}'
                )
        dataset = DriveLMMo1Dataset(
            root=ds_collections[ds_name]['root'],
            split=ds_collections[ds_name]['split'],
            prompt=prompt,
            image_path=ds_collections[ds_name]['image_root'],
            # image_meta = ds_collections[ds_name]["image_meta"],
            input_size=image_size,
            dynamic_image_size=args.dynamic,
            use_thumbnail=use_thumbnail,
            max_num=args.max_num,
            limit=args.limit,
            paper_sixview_tiles=args.paper_sixview_tiles,
        )
        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            sampler=InferenceSampler(len(dataset)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=partial(collate_fn, tokenizer=tokenizer),
        )

        outputs = []
        visual_feature_cache = {}
        visual_cache_hits = 0
        visual_cache_misses = 0
        for idx, (pixel_values, questions, answers, data_ids, image_files) in tqdm(enumerate(dataloader)):
            if all(data_id in completed_ids for data_id in data_ids):
                continue
            pixel_values = pixel_values.to(torch.bfloat16).cuda()
            visual_features = None
            if args.cache_visual_features:
                if len(image_files) != 1:
                    raise ValueError('--cache-visual-features currently supports batch_size=1 only.')
                cache_key = image_files[0]
                visual_features = visual_feature_cache.get(cache_key)
                if visual_features is None:
                    with torch.no_grad():
                        visual_features = model.extract_feature(pixel_values).detach()
                    if args.visual_cache_device == 'cpu':
                        visual_features = visual_features.cpu()
                    visual_feature_cache[cache_key] = visual_features
                    visual_cache_misses += 1
                else:
                    visual_cache_hits += 1
                    if args.visual_cache_device == 'cpu':
                        visual_features = visual_features.to(pixel_values.device, non_blocking=True)
                        
            generation_config = dict(
                num_beams=args.num_beams,
                max_new_tokens=ds_collections[ds_name]['max_new_tokens'],
                min_new_tokens=ds_collections[ds_name]['min_new_tokens'],
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
            )
            chat_output = model.chat(
                tokenizer=tokenizer,
                pixel_values=pixel_values,
                question=questions[0],
                generation_config=generation_config,
                visual_features=visual_features,
                visual_pruning_config=pruning_config,
                return_pruning_meta=args.emit_routing_meta,
            )
            if args.emit_routing_meta:
                pred, routing_meta = chat_output
            else:
                pred = chat_output
                routing_meta = None
            if routing_meta is not None and idx < args.log_routing_limit:
                print(
                    f"[visual-pruning] {data_ids[0]} mode={routing_meta['mode']} "
                    f"keep={routing_meta['total_keep_ratio']:.4f} "
                    f"tokens={routing_meta['tokens_after']}/{routing_meta['tokens_before']} "
                    f"complexity={routing_meta['complexity_proxy']:.3f}"
                )
            

            preds = [pred]

            for question, pred, answer, data_id in zip(questions, preds, answers, data_ids):
                output_item = {
                    'question': question,
                    'answer': pred,
                    'gt_answers': answer,
                    'id': data_id
                }
                if routing_meta is not None:
                    output_item['routing'] = routing_meta
                outputs.append(output_item)
                if args.resume:
                    _append_progress_item(progress_path, output_item)
                    completed_ids.add(data_id)

        if args.cache_visual_features and torch.distributed.get_rank() == 0:
            print(
                f'[visual-cache] entries={len(visual_feature_cache)} '
                f'hits={visual_cache_hits} misses={visual_cache_misses} '
                f'device={args.visual_cache_device}'
            )

        torch.distributed.barrier()

        world_size = torch.distributed.get_world_size()
        merged_outputs = [None for _ in range(world_size)]
        torch.distributed.all_gather_object(merged_outputs, json.dumps(outputs))

        merged_outputs = [json.loads(_) for _ in merged_outputs]
        merged_outputs = [_ for _ in itertools.chain.from_iterable(merged_outputs)]
        if args.resume:
            existing_ids = {item['id'] for item in merged_outputs}
            resumed_kept = [item for item in resumed_items if item['id'] not in existing_ids]
            merged_outputs = resumed_kept + merged_outputs

        if torch.distributed.get_rank() == 0:
            print(f'Evaluating {ds_name} ...')
            time_prefix = time.strftime('%y%m%d%H%M%S', time.localtime())
            results_file = f'{ds_name}_{time_prefix}.json'
            output_path = os.path.join(args.out_dir, results_file)

            with open(output_path, 'w') as f:
                json.dump(merged_outputs, f, indent=4)
            if args.resume:
                with open(latest_output_path, 'w') as f:
                    json.dump(merged_outputs, f, indent=4)
            print('Results saved to {}'.format(output_path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--datasets', type=str, default='DriveLMMo1')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--num-beams', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dynamic', action='store_true', default=False)
    parser.add_argument(
        '--paper-sixview-tiles',
        action='store_true',
        help='split each stitched 3x2 multiview PNG into six 448x448 tiles, giving 6*256=1536 visual tokens for Prune2Drive table matching',
    )
    parser.add_argument(
        '--max-num',
        type=int,
        default=None,
        help='maximum dynamic image patches; default follows model.config.max_dynamic_patch',
    )
    parser.add_argument('--limit', type=int, default=None, help='optional per-dataset item limit for smoke runs')
    parser.add_argument('--load-in-8bit', action='store_true')
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument(
        '--visual-pruning-mode',
        type=str,
        default='full',
        choices=VISUAL_PRUNING_MODES,
        help=(
            'visual token pruning mode; full preserves baseline behavior. '
            'fixed uses a per-patch topk with fixed keep ratio; '
            'p2d_mainline_sixview runs the P2D HBR routing on six stitched views.'
        ),
    )
    parser.add_argument('--visual-keep-ratio', type=float, default=1.0, help='per-patch keep ratio for fixed visual pruning')
    parser.add_argument('--probe-relevance-temp', type=float, default=0.03)
    parser.add_argument('--probe-min-keep-ratio', type=float, default=0.055)
    parser.add_argument('--probe-max-keep-ratio', type=float, default=0.13)
    parser.add_argument(
        '--prune-target-tokens-after',
        type=int,
        default=0,
        help='optional absolute visual-token budget after pruning; useful for Prune2Drive paper-budget matching',
    )
    parser.add_argument('--probe-budget-center', type=float, default=0.72)
    parser.add_argument('--probe-budget-scale', type=float, default=6.0)
    parser.add_argument('--prune-min-tokens-per-patch', type=int, default=1)
    parser.add_argument(
        '--prune-view-relevance-temp',
        type=float,
        default=0.0,
        help='optional view-level temperature; 0 reuses --probe-relevance-temp to match the P2D core',
    )
    parser.add_argument('--prune-selector-mode', type=str, default='farway', choices=['farway', 'topk'])
    parser.add_argument('--prune-farway-seed-ratio', type=float, default=0.25)
    parser.add_argument('--emit-routing-meta', action='store_true', help='include visual pruning metadata in output JSON')
    parser.add_argument('--log-routing-limit', type=int, default=5)
    parser.add_argument(
        '--resume',
        action='store_true',
        help='append per-sample progress to <dataset>_progress.jsonl and skip completed ids on restart; currently supports world_size=1 only',
    )
    parser.add_argument(
        '--cache-visual-features',
        action='store_true',
        help='cache encoded image features by stitched image path to avoid repeated ViT encoding',
    )
    parser.add_argument(
        '--visual-cache-device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='where to keep cached visual features; cuda is faster, cpu uses less VRAM',
    )
    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)

    args.datasets = args.datasets.split(',')
    print('datasets:', args.datasets)
    assert args.batch_size == 1, 'Only batch size 1 is supported'

    torch.distributed.init_process_group(
        backend='nccl',
        world_size=int(os.getenv('WORLD_SIZE', '1')),
        rank=int(os.getenv('RANK', '0')),
    )

    torch.cuda.set_device(int(os.getenv('LOCAL_RANK', 0)))

    checkpoint_path = args.checkpoint or "./models/drivelmmo1/weights"
    model, tokenizer = load_model_and_tokenizer(checkpoint_path)
    image_size = model.config.force_image_size or model.config.vision_config.image_size
    use_thumbnail = model.config.use_thumbnail
    if args.max_num is None:
        args.max_num = getattr(model.config, 'max_dynamic_patch', 6)

    total_params = sum(p.numel() for p in model.parameters()) / 1e9
    if total_params > 20 or args.dynamic:
        args.num_beams = 1
        print(f'[test] total_params: {total_params}B, use num_beams: {args.num_beams}')
    else:
        print(f'[test] total_params: {total_params}B')
    print(f'[test] image_size: {image_size}')
    print(f'[test] template: {model.config.template}')
    print(f'[test] dynamic_image_size: {args.dynamic}')
    print(f'[test] paper_sixview_tiles: {args.paper_sixview_tiles}')
    print(f'[test] use_thumbnail: {use_thumbnail}')
    print(f'[test] max_num: {args.max_num}')

    evaluate_chat_model()
