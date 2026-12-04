"""Keep all 6,160 supplied split rows while adding IECDF domain labels.

Repeated texts/images are intentionally retained. Conflicting JSON domain
labels use the majority label, with ties resolved by first occurrence.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    records = defaultdict(list)
    for filename in ('fake_release_all.json', 'real_release_all.json'):
        for line in (args.source / filename).open(encoding='utf-8'):
            row = json.loads(line)
            records[str(row['content'])].append(row)

    audit = []
    for split in ('train', 'val', 'test'):
        frame = pd.read_excel(args.source / f'{split}_datasets.xlsx')
        categories = []
        for index, row in frame.iterrows():
            matches = records[str(row['content'])]
            if not matches:
                raise ValueError(f'{split} row {index}: no original JSON match')
            if any(int(item['label']) != 1 - int(row['label']) for item in matches):
                raise ValueError(f'{split} row {index}: label disagreement')
            counts = Counter(str(item['category']) for item in matches)
            chosen = max(counts, key=counts.get)
            categories.append(chosen)
            if len(counts) > 1:
                audit.append({'split': split, 'row': int(index),
                              'issue': 'conflicting_domain', 'resolution': chosen,
                              'votes': dict(counts)})
        frame['category'] = categories
        frame.to_excel(args.output / f'{split}_datasets.xlsx', index=False)
        print(f'{split}: {len(frame)} rows, {frame.category.nunique()} domains')

    for dirname in ('rumor_images', 'nonrumor_images'):
        link = args.output / dirname
        if not link.exists() and not link.is_symlink():
            link.symlink_to((args.source / dirname).resolve(), target_is_directory=True)
    (args.output / 'domain_resolution.json').write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'domain conflicts: {len(audit)}')


if __name__ == '__main__':
    main()
