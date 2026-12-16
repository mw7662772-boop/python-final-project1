import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')

import argparse
import csv
import html
import json
import math
from pathlib import Path
import shutil
import sys
import numpy as np
from clip import CLIP


class Test:
    def __init__(self, full_gallery=False, weights=None):
        self.root = Path(__file__).resolve().parent
        self.project = self.root.parent
        self.demo_root = self.root / 'demo_data'
        self.gallery_path = self.project / 'openclip_teacher/runs/current/gallery.npz'
        self.sources_path = self.project / 'datasets/sources.csv'
        cases_path = self.demo_root / 'cases.json'
        reference_path = self.demo_root / 'reference.npz'
        missing_demo = [p for p in (cases_path, reference_path) if not p.is_file()]
        if missing_demo:
            raise FileNotFoundError(
                'demo data not found: ' + ', '.join(str(p) for p in missing_demo) +
                '\ndemo_data/ is versioned with this repository; restore it with '
                '"git checkout -- demo_data" or rebuild it with "python demo_data/rebuild.py".')
        if full_gallery:
            missing_gallery = [p for p in (self.sources_path, self.gallery_path) if not p.is_file()]
            if missing_gallery:
                raise FileNotFoundError(
                    '--full-gallery needs the external 20,000-candidate dataset, which is not '
                    'distributed with this repository. Missing:\n  ' +
                    '\n  '.join(str(p) for p in missing_gallery) +
                    '\nUse the default demo gallery (python test.py --check), or prepare the '
                    'dataset as described in README "Optional: full 20,000-candidate gallery".')
        self.model = CLIP(weights)
        with cases_path.open(encoding='utf-8') as f:
            self.demo = json.load(f)
        self.gallery = self.demo['gallery']
        # Every demo feature is calculated by the model's own NumPy encoder.
        self.images = np.concatenate([self.model.encode_image(self.demo_root / row['image']) for row in self.gallery])
        self.texts = self.model.encode_text([row['text'] for row in self.gallery])
        self.demo_images = self.images
        self.demo_texts = self.texts
        if full_gallery:
            with self.sources_path.open(encoding='utf-8-sig', newline='') as f:
                sources = list(csv.DictReader(f))
            self.gallery = []
            for row in sources:
                caption = ' '.join(html.unescape(row['caption']).split())
                headline = ' '.join(html.unescape(row['headline']).split())
                self.gallery.append(dict(article_id=row['article_id'], image=row['image_path'],
                                         caption=caption, headline=headline, text=caption + ' ' + headline, url=row['url']))
            with np.load(self.gallery_path, allow_pickle=False) as data:
                self.images = data['image_embeddings']
                self.texts = data['text_embeddings']
            self.image_root = self.project / 'datasets'
        else:
            self.image_root = self.demo_root

    def text_to_image(self, text, top_k=1):
        scores = self.model.similarity(self.images, self.model.encode_text(text))[:, 0]
        return self.results(scores, top_k)

    def image_to_text(self, image, top_k=1):
        scores = self.model.similarity(self.model.encode_image(image), self.texts)[0]
        return self.results(scores, top_k)

    def results(self, scores, top_k):
        results = []
        for index in self.model.rank(scores)[:top_k]:
            row = self.gallery[int(index)]
            results.append(dict(score=float(scores[index]), article_id=row['article_id'],
                                image=str(self.image_root / row['image']), caption=row['caption'],
                                headline=row['headline'], url=row['url']))
        return results

    def show(self, results, kind):
        result = results[0]
        if kind == 'text':
            print(result['image'])
        else:
            print('caption:', result['caption'])
            print('headline:', result['headline'])

    def interact(self, output=None):
        print('直接输入文字，或粘贴图片路径。输入 q 退出。')
        while True:
            value = input('\n你 > ').strip()
            if value.lower() in ('q', 'quit', 'exit'):
                break
            if not value:
                continue
            if value.startswith('text:'):
                kind, value = 'text', value[5:].strip()
            elif value.startswith('image:'):
                kind, value = 'image', value[6:].strip()
            else:
                value = value.strip('"').strip("'")
                kind = 'image' if Path(value).is_file() else 'text'
            value = value.strip('"').strip("'")
            results = self.text_to_image(value) if kind == 'text' else self.image_to_text(value)
            self.show(results, kind)
            if output:
                self.save(results, output / kind)

    def save(self, results, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for rank, result in enumerate(results, 1):
            shutil.copy2(result['image'], directory / f'{rank:02}.jpg')
            (directory / f'{rank:02}.txt').write_text(result['caption'] + '\n' + result['headline'], encoding='utf-8')
        (directory / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    def run(self):
        images, texts = self.demo_images, self.demo_texts
        records = self.demo['gallery']
        with np.load(self.demo_root / 'reference.npz', allow_pickle=False) as reference:
            np.testing.assert_array_equal(self.model.preprocess_text([row['text'] for row in records]), reference['tokens'])
            np.testing.assert_allclose(images, reference['image_embeddings'], rtol=5e-4, atol=5e-5)
            np.testing.assert_allclose(texts, reference['text_embeddings'], rtol=5e-4, atol=5e-5)
        print('PASS: image/text embeddings agree with teacher FP32 reference')
        loss = self.model.contrastive_loss(images, texts)
        assert math.isfinite(loss) and loss >= 0
        print('PASS: symmetric CLIP loss =', loss)
        for case in self.demo['cases']:
            index = case['query_index']
            if case['direction'] == 'text_to_image':
                scores = self.model.similarity(self.images, texts[index:index + 1])[:, 0]
            else:
                scores = self.model.similarity(images[index:index + 1], self.texts)[0]
            order = self.model.rank(scores)
            assert self.gallery[int(order[0])]['article_id'] == case['expected_article_id'], case['case_id']
            print(case['case_id'], 'PASS', self.gallery[int(order[0])]['headline'])
        print('Passed 10/10 curated examples;', len(self.gallery), 'candidates; this is not dataset accuracy.')


def main():
    parser = argparse.ArgumentParser(description='Fine-tuned NumPy OpenCLIP image/text retrieval')
    parser.add_argument('--text', help='Any text query')
    parser.add_argument('--image', type=Path, help='Any local image query')
    parser.add_argument('--weights', type=Path, help='Path to openclip.npz (default: ./openclip.npz or $OPENCLIP_WEIGHTS)')
    parser.add_argument('--full-gallery', action='store_true', help='Search 20000 candidates; needs external dataset artifacts, see README')
    parser.add_argument('--output', type=Path, help='Export retrieved images and captions')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--check', action='store_true', help='Run reference and ten-case numerical checks')
    args = parser.parse_args()
    interactive = args.interactive or (not args.check and args.text is None and args.image is None)
    if interactive:
        print('正在加载模型和图片库……', flush=True)
    lab = Test(args.full_gallery, weights=args.weights)
    for kind, query in (('text', args.text), ('image', args.image)):
        if query is not None:
            results = lab.text_to_image(query) if kind == 'text' else lab.image_to_text(query)
            lab.show(results, kind)
            if args.output:
                lab.save(results, args.output / kind)
    if args.check:
        lab.run()
    if interactive:
        lab.interact(args.output)


if __name__ == '__main__':
    try:
        main()
    except FileNotFoundError as exc:
        print(f'错误: {exc}', file=sys.stderr)
        raise SystemExit(1)
