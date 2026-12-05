"""Build the course site from separate reports and verified measured summaries."""
from pathlib import Path
import argparse
import csv
import math
import statistics
import html
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def accuracy_text(mean, sd):
    if mean is None:
        return 'Chưa đo'
    if sd is None:
        return f'{mean*100:.2f}% · SD chưa xác định'
    return f'{mean*100:.2f} ± {sd*100:.2f}%'


A1_NAMES = {
    'resnet18_scratch': 'ResNet18 · từ đầu',
    'resnet18_head': 'ResNet18 · chỉ học head',
    'resnet18_partial': 'ResNet18 · fine-tuning một phần',
    'resnet18_full': 'ResNet18 · fine-tuning toàn phần',
    'swin_t_head': 'Swin-T · chỉ học head',
    'swin_t_partial': 'Swin-T · fine-tuning một phần',
    'swin_t_full': 'Swin-T · fine-tuning toàn phần',
}


def result_markup(exercises):
    rows = []
    for key in ['e1_softmax', 'e1_mlp', 'e1_cnn', 'e3_gru_rows']:
        row = next(r for r in exercises if r['id'] == key)
        mean, sd = row['test_accuracy_mean'], row['test_accuracy_std']
        value = accuracy_text(mean, sd)
        width = 0 if mean is None else mean*100
        rows.append(f'<div class="result-row"><span>{html.escape("GRU (hàng ảnh)" if key == "e3_gru_rows" else row["label"])}</span><div class="result-track"><i style="--score:{width:.3f}%"></i></div><strong>{value}</strong></div>')
    return ''.join(rows)


def a1_markup(assignment):
    rows = assignment['groups']
    if assignment['dataset'] != 'ethz/food101' or sorted(row['experiment'] for row in rows) != sorted(A1_NAMES):
        raise ValueError('A1 requires all seven Food-101 configurations.')
    if any(row['seed'] != assignment['seed'] or row['test_images'] != 25250 for row in rows):
        raise ValueError('A1 requires complete Food-101 test results for the recorded seed.')

    def display_number(value, digits=2):
        return f'{value:.{digits}f}'.replace('.', ',')

    values_by_model = {row['experiment']: row for row in rows}
    rendered = []
    for row in rows:
        values = [f"{display_number(100 * row['val_accuracy'])}%", f"{display_number(100 * row['test_accuracy'])}%",
                  display_number(row['test_macro_f1'], 4), display_number(row['n_trainable'] / 1e6),
                  display_number(row['train_seconds'] / 60)]
        rendered.append(f'<tr><th scope="row">{html.escape(A1_NAMES[row["experiment"]])}</th>'
                        + ''.join(f'<td>{value}</td>' for value in values) + '</tr>')
    scratch = values_by_model['resnet18_scratch']
    pretrained = values_by_model['resnet18_full']
    feature = values_by_model[assignment['validation_selected']]
    finding = (f"Dưới cùng lịch {scratch['epochs']} epoch, accuracy test đạt "
               f"{display_number(100 * scratch['test_accuracy'])}% với ResNet18 khởi tạo ngẫu nhiên và "
               f"{display_number(100 * pretrained['test_accuracy'])}% với ResNet18 khởi tạo ImageNet.")
    pair = assignment['top_confusion']
    errors = (f"Với {A1_NAMES[feature['experiment']]}, hướng nhầm lẫn thường gặp nhất là "
              f"{pair['target']} thành {pair['prediction']} ({pair['count']} ảnh).")
    count = len(rows)
    return [
        ('A1_STATUS', f'{count} lượt huấn luyện · {count} lượt đánh giá trên tập test'),
        ('A1_RESULTS', ''.join(rendered)),
        ('A1_TRAIN_COUNT', f"{assignment['split']['train']:,}".replace(',', '.')),
        ('A1_VAL_COUNT', f"{assignment['split']['validation']:,}".replace(',', '.')),
        ('A1_FINDING', html.escape(finding)),
        ('A1_ERRORS', html.escape(errors)),
        ('A1_FEATURE_MODEL', html.escape(A1_NAMES[feature['experiment']])),
        ('A1_FEATURE', display_number(100 * feature['test_accuracy']) + '<small>%</small>'),
        ('A1_PROTOCOL', html.escape(assignment['protocol'])),
        ('A1_TRANSFORMS', html.escape(assignment['transforms'])),
    ]


def a2_markup(report):
    evidence = report / 'notebook-evidence'
    with (evidence / 'results.csv').open(newline='') as stream:
        results = list(csv.DictReader(stream))
    variants = ('FULL', 'NO_BAS')
    variant_names = {'FULL': 'PIDNet-S (đủ loss)', 'NO_BAS': 'PIDNet-S (bỏ BAS-Loss)',
                     'PIDNet-S, published': 'PIDNet-S (paper)',
                     'Released author checkpoint': 'Checkpoint tác giả'}
    if len(results) != 6 or any(
        sorted(int(row['seed']) for row in results if row['variant'] == variant) != [42, 43, 44]
        for variant in variants
    ):
        raise ValueError('A2 requires FULL and NO_BAS test results for seeds 42, 43, and 44.')
    metrics = {}
    rows = []
    for variant in variants:
        group = [row for row in results if row['variant'] == variant]
        metrics[variant] = {}
        for key in ('test_miou', 'test_macro_dice', 'train_seconds'):
            values = [float(row[key]) for row in group]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f'Nonfinite A2 metric: {variant}/{key}')
            metrics[variant][key] = (statistics.mean(values), statistics.stdev(values))
        values = [accuracy_text(*metrics[variant][key]).replace('.', ',')
                  for key in ('test_miou', 'test_macro_dice')]
        seconds, sd = metrics[variant]['train_seconds']
        values.append(f'{seconds / 60:.2f} ± {sd / 60:.2f} phút'.replace('.', ','))
        rows.append(f'<tr><th scope="row">{html.escape(variant_names[variant])}</th>' +
                    ''.join(f'<td>{value}</td>' for value in values) + '</tr>')
    paired = []
    for seed in (42, 43, 44):
        values = {row['variant']: float(row['test_miou']) for row in results if int(row['seed']) == seed}
        paired.append(values['FULL'] - values['NO_BAS'])
    delta = f'{100 * statistics.mean(paired):+.2f}'.replace('.', ',').replace('-', '−')
    delta_sd = f'{100 * statistics.stdev(paired):.2f}'.replace('.', ',')
    finding = (f'Bản đủ loss có mIoU cao hơn bản bỏ BAS-Loss trung bình {delta.lstrip("+")} ± {delta_sd} '
               'điểm phần trăm qua ba cặp seed. Kiến trúc và thiết lập train được giữ giống nhau.')
    with (evidence / 'paper_comparison.csv').open(newline='') as stream:
        comparison = list(csv.DictReader(stream))
    comparison_rows = []
    for row in comparison:
        miou = float(row['mIoU (%)'])
        fps = float(row['FPS']) if row['FPS'] else float('nan')
        values = [row['Training images'], f'{miou:.2f}%'.replace('.', ','),
                  row['GPU'], '—' if not math.isfinite(fps) else f'{fps:.1f}'.replace('.', ',')]
        comparison_rows.append(f'<tr><th scope="row">{html.escape(variant_names.get(row["Model"], row["Model"]))}</th>' +
                               ''.join(f'<td>{html.escape(value)}</td>' for value in values) + '</tr>')
    return [('A2_STATUS', '6 lượt huấn luyện và 6 lượt đánh giá trên tập test CamVid.'),
            ('A2_RESULTS', ''.join(rows)), ('A2_FINDING', html.escape(finding)),
            ('A2_COMPARISON', ''.join(comparison_rows))]


def exercise_finding(exercises):
    exercise_values = {row['id']: row for row in exercises}
    finding = 'Độ chính xác trung bình trên tập test: ' + '; '.join(
        f'{name} {accuracy_text(exercise_values[key]["test_accuracy_mean"], exercise_values[key]["test_accuracy_std"])}'
        for key, name in [('e1_cnn', 'CNN'), ('e1_mlp', 'MLP'), ('e3_gru_rows', 'GRU đọc hàng')]) + '.'
    return ('EX_FINDING', html.escape(finding))


def build_site(output: Path) -> Path:
    output = Path(output).resolve()
    protected = [ROOT, ROOT / 'site', ROOT / 'reports']
    if any(output == p or (p != ROOT and p in output.parents) for p in protected):
        raise ValueError('Use a separate build directory, not the source directories.')
    output.mkdir(parents=True, exist_ok=True)
    ex = ROOT / 'reports/exercises'
    a1 = ROOT / 'reports/assignment1'
    a2 = ROOT / 'reports/assignment2'
    summaries = json.loads((ex / 'notebook-evidence/summary.json').read_text())
    assignment = json.loads((a1 / 'notebook-evidence/summary.json').read_text())
    count = sum(row['n_train_runs'] for row in summaries)
    tested = sum(row['n_test_runs'] for row in summaries)
    status = ('Báo cáo chưa có kết quả thực nghiệm.' if not count else
              f'Đã tổng hợp {count} lượt huấn luyện và {tested} lượt đánh giá trên tập test Fashion-MNIST.')
    replacements = [('STATUS', html.escape(status)), ('RESULTS', result_markup(summaries)),
                    exercise_finding(summaries)] + a1_markup(assignment) + a2_markup(a2)
    for name in ['index.html', 'a1.html', 'a2.html']:
        source = (ROOT / 'site' / name).read_text()
        for token, value in replacements:
            source = re.sub(rf'<!--{token}-->.*?<!--/{token}-->', lambda _: value, source, flags=re.DOTALL)
        (output / name).write_text(source)
    for name in ['styles.css', 'app.js', 'favicon.svg']:
        shutil.copy2(ROOT / 'site' / name, output / name)
    (output / 'reports').mkdir(exist_ok=True)
    for directory, name in [(ex, 'exercises.pdf'), (a1, 'assignment1.pdf'), (a2, 'assignment2.pdf')]:
        shutil.copy2(directory / name, output / 'reports' / name)
    a1_media = output / 'a1-media'
    a1_media.mkdir(exist_ok=True)
    for name in ('class_counts.png', 'training_samples.png', 'image_sizes.png', 'augmentation_examples.png', 'confusion_focus.png'):
        shutil.copy2(a1 / 'notebook-evidence/figures' / name, a1_media / name)
    media = output / 'a2-media'
    media.mkdir(exist_ok=True)
    for name, source in [('dataset.png', 'eda_class_distribution.png'), ('examples.png', 'qualitative_comparison.png')]:
        shutil.copy2(a2 / 'notebook-evidence/figures' / source, media / name)
    shutil.copy2(a2 / 'demo.mp4', media / 'demo.mp4')
    (output / 'results.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + '\n')
    shutil.copy2(a1 / 'notebook-evidence/summary.json', output / 'a1-results.json')
    (output / 'a1-swin-followup.json').unlink(missing_ok=True)
    for name in ('results.csv', 'summary.csv', 'paper_comparison.csv'):
        shutil.copy2(a2 / 'notebook-evidence' / name, output / ('a2-' + name))
    (output / '.nojekyll').touch()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/site')
    print(build_site(parser.parse_args().output))
