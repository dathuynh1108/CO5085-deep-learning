"""Build the course site from separate reports and verified measured summaries."""
from itertools import groupby
from pathlib import Path
import argparse
import base64
import struct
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
    return f'{mean*100:.2f} ± {sd*100:.2f}%'.replace('.', ',')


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
    finding = (f"Sau {scratch['epochs']} epoch, test accuracy đạt "
               f"{display_number(100 * scratch['test_accuracy'])}% với ResNet18 khởi tạo ngẫu nhiên và "
               f"{display_number(100 * pretrained['test_accuracy'])}% với ResNet18 pretrained trên ImageNet.")
    count = len(rows)
    return [
        ('A1_STATUS', f'{count} lượt huấn luyện · {count} lượt đánh giá trên tập test'),
        ('A1_RESULTS', ''.join(rendered)),
        ('A1_FINDING', html.escape(finding)),
        ('A1_FEATURE_MODEL', html.escape(A1_NAMES[feature['experiment']])),
        ('A1_FEATURE', display_number(100 * feature['test_accuracy']) + '<small>%</small>'),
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
                  row['GPU'], '—' if not math.isfinite(fps) else f'{fps:.2f}'.replace('.', ',')]
        comparison_rows.append(f'<tr><th scope="row">{html.escape(variant_names.get(row["Model"], row["Model"]))}</th>' +
                               ''.join(f'<td>{html.escape(value)}</td>' for value in values) + '</tr>')
    return [('A2_RESULTS', ''.join(rows)), ('A2_FINDING', html.escape(finding)),
            ('A2_COMPARISON', ''.join(comparison_rows))]


def exercise_finding(exercises):
    means = {row['id']: row['test_accuracy_mean'] * 100 for row in exercises}
    finding = (f"Trong E1, CNN đạt {means['e1_cnn']:.2f}% accuracy trên tập test, "
               f"cao hơn MLP {means['e1_cnn'] - means['e1_mlp']:.2f} điểm phần trăm. "
               f"Trong E3, GRU đọc theo hàng đạt {means['e3_gru_rows']:.2f}%.")
    return ('EX_FINDING', re.sub(r'(?<=\d)\.(?=\d)', ',', finding))


STUDIES = {
    "E1": ("Softmax, MLP và CNN", "So sánh ba mô hình khi đưa cùng một ảnh vào dưới dạng vector 784 giá trị hoặc lưới 28 × 28 pixel."),
    "E2": ("Multi-head self-attention", "So sánh ba cách tạo token từ ảnh và đối chiếu phép tính attention từng bước với MultiheadAttention của PyTorch."),
    "E3": ("LSTM và GRU", "So sánh cách đọc ảnh theo hàng và theo patch. Thử đảo thứ tự token trên cùng một nhóm ảnh validation để xem dự đoán thay đổi ra sao."),
    "A1": ("ResNet18 và Swin-T", "So sánh bảy cấu hình trên Food-101 để đo ảnh hưởng của trọng số ImageNet và số lớp được cập nhật khi fine-tuning."),
    "A2": ("Phân đoạn ảnh đường phố với PIDNet-S", "Phân tích kiến trúc ba nhánh của PIDNet tại CVPR 2023 và đánh giá ảnh hưởng của BAS-Loss trên CamVid."),
}
DATASETS = {
    "E": ("Fashion-MNIST", "70.000 ảnh xám · 10 lớp", "54.000 train · 6.000 validation · 10.000 test"),
    "A1": ("Food-101", "101.000 ảnh · 101 món ăn", "68.117 train · 7.575 validation · 25.250 test"),
    "A2": ("CamVid", "701 khung hình · 11 lớp", "367 train · 101 validation · 233 test"),
}


def table_markup(table):
    """Keep pandas row and column spans, but discard styles and other HTML."""
    def safe_tag(match):
        closing, tag, attributes = match.groups()
        if tag not in {"table", "thead", "tbody", "tr", "th", "td"}:
            return ""
        spans = re.findall(r'\b(rowspan|colspan)="([0-9]+)"', attributes)
        attrs = "".join(f' {key}="{value}"' for key, value in spans)
        return f"<{closing}{tag}{attrs}>"

    return re.sub(r"<(/?)(\w+)([^>]*)>", safe_tag, table)


def notebook_cell(cell, number, label, media):
    """Show code on demand and preserve the order of saved notebook outputs."""
    code = html.escape("".join(cell["source"]).strip())
    parts = [f'<details class="code-cell" id="cell-{number}"><summary>'
             f'<span>{number:02}</span> {label}</summary><pre><code>{code}</code></pre></details>']
    outputs = [o for o in cell["outputs"] if o.get("name") != "stderr"]
    figure = 0
    for is_stream, group in groupby(outputs, key=lambda o: o["output_type"] == "stream"):
        if is_stream:
            logs = "".join("".join(o["text"]) for o in group).strip()
            if logs and not code.startswith("%pip"):
                stream = f'<pre class="output" tabindex="0">{html.escape(logs)}</pre>'
                if logs.count("\n") > 25:
                    stream = f'<details class="run-log"><summary>Log theo epoch</summary>{stream}</details>'
                parts.append(stream)
            continue

        for output in group:
            data = output.get("data", {})
            if "image/png" in data:
                figure += 1
                image = base64.b64decode(data["image/png"])
                width, height = struct.unpack(">II", image[16:24])
                file = media / f"{number}-{figure}.png"
                file.write_bytes(image)
                src = f"{media.name}/{file.name}"
                parts.append(f'<figure class="data-figure"><a href="{src}">'
                             f'<img loading="lazy" width="{width}" height="{height}" src="{src}" '
                             f'alt="{label} · hình {figure}"></a></figure>')
            elif "text/html" in data:
                table = re.search(r"<table\b.*?</table>", "".join(data["text/html"]), re.S)
                if table:
                    values = table_markup(table[0])
                    parts.append(f'<div class="table-wrap dataframe" tabindex="0">{values}</div>')
            elif "text/plain" in data:
                text = "".join(data["text/plain"])
                parts.append(f'<pre class="output">{html.escape(text)}</pre>')
    return "\n".join(parts)


def study_page(name, home, output):
    site = ROOT / "site"
    body = (site / f"{name.lower()}.html").read_text()
    notebook = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    labels = (site / "cells" / f"{name}.txt").read_text().splitlines()
    media = output / f"{name.lower()}-figures"
    media.mkdir(exist_ok=True)
    rendered = []

    def insert_cells(match):
        start, end = map(int, match.groups())
        rendered.extend(range(start, end + 1))
        return "\n".join(notebook_cell(cells[n-1], n, labels[n-1], media)
                         for n in range(start, end + 1))

    sections = re.findall(r'<section class="detail-section" id="([^"]+)">\s*<h2>(.*?)</h2>', body)
    sections.append(("files", "Tài liệu"))
    toc = "".join(f'<a href="#{anchor}"><span>{i:02}</span>{title}</a>'
                  for i, (anchor, title) in enumerate(sections, 1))
    body = re.sub(r"<!--CELLS (\d+)-(\d+)-->", insert_cells, body)
    if rendered != list(range(1, len(cells) + 1)) or len(labels) != len(cells):
        raise ValueError(f"Review the cell order in {name} after notebook edits.")

    title, intro = STUDIES[name]
    dataset, sample, counts = DATASETS["E" if name.startswith("E") else name]
    bundle = {"A1": "assignment1", "A2": "assignment2"}.get(name, "exercises")
    names = list(STUDIES)
    next_code = names[(names.index(name) + 1) % len(names)]
    header = home.split('<main id="main">')[0]
    header = re.sub(r"<title>.*?</title>", f"<title>{name} · {title} · CO5085</title>", header)
    header = re.sub(r'<meta name="description" .*?>', f'<meta name="description" content="{intro}">', header)
    footer = home.split("</main>")[-1]
    video_links = ""
    if name == "A2":
        video_links = (
            '<div class="small-links">'
            '<a class="text-link" href="https://youtu.be/2FmpBPymwqk">Video trình bày A2 · YouTube ↗</a>'
            '<a class="text-link" href="a2-media/demo.mp4">Demo CamVid · MP4 ↗</a>'
            '</div>'
        )
    content = (site / "study.html").read_text().format(
        name=name, title=title, intro=intro, dataset=dataset, sample=sample, counts=counts,
        video_links=video_links,
        notebook=f"https://github.com/dathuynh1108/CO5085-deep-learning/blob/main/notebooks/{name}.ipynb",
        bundle=bundle, toc=toc, body=body, next_code=next_code, next_page=next_code.lower(),
        next_title=STUDIES[next_code][0],
    )
    return header + '<main id="main">' + content + "</main>" + footer


def build_site(output: Path) -> Path:
    output = Path(output).resolve()
    protected = [ROOT, ROOT / 'site', ROOT / 'reports', ROOT / 'slides', ROOT / 'notebooks']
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
    home = (ROOT / "site/index.html").read_text()
    links = "".join(
        f'<a href="{name.lower()}.html"><span>{name}</span><div>{title}'
        f'<small>{DATASETS[name if name.startswith("A") else "E"][0]}</small></div>→</a>'
        for name, (title, _) in STUDIES.items()
    )
    replacements.append(("STUDIES", links))
    for name in ["index", *STUDIES]:
        source = home if name == "index" else study_page(name, home, output)
        for token, value in replacements:
            source = re.sub(rf'<!--{token}-->.*?<!--/{token}-->', lambda _: value, source, flags=re.DOTALL)
        (output / f"{name.lower()}.html").write_text(source)
    for name in ['styles.css', 'app.js', 'favicon.svg']:
        shutil.copy2(ROOT / 'site' / name, output / name)
    (output / 'reports').mkdir(exist_ok=True)
    for directory, name in [(ex, 'exercises.pdf'), (a1, 'assignment1.pdf'), (a2, 'assignment2.pdf')]:
        shutil.copy2(directory / name, output / 'reports' / name)
    (output / "slides").mkdir(exist_ok=True)
    for deck in ("exercises", "assignment1", "assignment2"):
        shutil.copy2(ROOT / f"slides/{deck}.pdf", output / "slides")
    media = output / "a2-media"
    shutil.copytree(a2 / "assets/pidnet", media / "pidnet", dirs_exist_ok=True)
    shutil.copy2(a2 / 'demo.mp4', media / 'demo.mp4')
    shutil.copy2(ex / 'notebook-evidence/summary.json', output / 'results.json')
    shutil.copy2(a1 / 'notebook-evidence/summary.json', output / 'a1-results.json')
    for name in ('results.csv', 'summary.csv', 'paper_comparison.csv'):
        shutil.copy2(a2 / 'notebook-evidence' / name, output / ('a2-' + name))
    (output / '.nojekyll').touch()
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/site')
    print(build_site(parser.parse_args().output))
