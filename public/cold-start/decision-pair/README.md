# H2. T-Decision и Qwen с одинаковым A/B readout

На 256 картах с 63 дефолтами T-Decision-1-0.8B показала ROC-AUC **0,6163**, Qwen3.5-0.8B — **0,4968**. Парная разность **+0,1196**, 95% bootstrap-интервал **[+0,0350; +0,2073]** по 2 000 повторов. Обе модели вернули 256 валидных оценок.

| Показатель | T-Decision 0.8B | Qwen 0.8B |
| --- | ---: | ---: |
| ROC-AUC | 0,6163 | 0,4968 |
| AP | 0,3019 | 0,2607 |
| Log loss | 0,5654 | 0,6891 |
| Медианная масса A/B в полном словаре | 0,0635% | 87,7933% |
| Медиана локального forward и чтения логитов, мс | 233,9 | 207,1 |

Ранжирование T-Decision здесь основано на отношении весов A и B после принудительного ограничения словаря. Медианная совокупная масса этих токенов до ограничения составляла 0,0635%. Результат относится к двум опубликованным чекпойнтам, этой разведочной подвыборке Taiwan и одному формату вопроса. Точная историческая ревизия Qwen при обучении T-Decision неизвестна. Также менялась параметризация выходной матрицы. Результат не устанавливает эффект отдельных компонентов дообучения или перенос на новый рынок.

[Метрики](metrics.json) · [Прогнозы T-Decision](predictions_tdecision.csv) · [Прогнозы Qwen](predictions_qwen.csv) · [Хеши прогнозов до соединения с исходами](prediction_freeze.json) · [Манифест прогона](run_manifest.json).

## Как воспроизвести

Методы, выборка и критерии остановки описаны в [протоколе](protocol.md). Повтор восстанавливает 256 форм из [публичной таблицы признаков](../learning/design.csv.gz) и сверяет SHA-256 с формами, измеренными в локальной серии. Отдельный локальный снимок заявок для повтора не требуется. Оцениватель использует [опубликованные исходы](../learning/outcomes.csv).

Используем CUDA BF16 и Python 3.12. Из корня репозитория в PowerShell:

```powershell
uv venv data/decision_pair/venv --python 3.12
$decisionPython = "data/decision_pair/venv/Scripts/python.exe"
uv pip install --python $decisionPython torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $decisionPython transformers==5.25.1 accelerate==1.16.0 scikit-learn==1.9.1 pandas==3.1.2 httpx==0.29.0
@"
from huggingface_hub import snapshot_download
items = {
    'tdecision': ('t-tech/T-Decision-1-0.8B', '5dc30f6f882da2d23cbadf9c26169d7f1594e27b'),
    'qwen': ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17'),
}
for name, (repo, revision) in items.items():
    snapshot_download(repo, revision=revision, local_dir='data/decision_pair/' + name,
        allow_patterns=['*.safetensors', '*.json', '*.jinja', '*.txt', 'src/tdecision_adapter.py'])
"@ | & $decisionPython -
$env:HF_HUB_OFFLINE = "1"
$env:USE_HUB_KERNELS = "0"
& $decisionPython -m research.cold_start.decision_pair register
& $decisionPython -m research.cold_start.decision_pair smoke
& $decisionPython -m research.cold_start.decision_pair score
& $decisionPython -m research.cold_start.decision_pair_eval
```

Повтор в чистой копии проекта создаст две таблицы прогнозов и зафиксирует их SHA-256 перед обращением к таблице исходов. Оцениватель принимает только таблицы, прошедшие фиксацию, и проверяет соответствие ID и групп на всей выбранной когорте. Прогнозы никогда не перезаписываются. Публичные прогнозы можно пересчитать последней командой без GPU и весов.

## Доступность размеров

Размеры скачиваемых шардов по API Hugging Face, десятичные ГБ. Модели пары загружаются в GPU последовательно.

| Размер | T-Decision | Qwen | Диск пары | RTX 4080 SUPER, 16 ГиБ |
| --- | ---: | ---: | ---: | --- |
| 0.8B | 2,72 | 1,75 | 4,47 | Выбранный размер |
| 2B | 6,46 | 4,55 | 11,01 | Возможен при последовательной загрузке |
| 4B | 11,62 | 9,32 | 20,94 | Зависит от свободной VRAM и промежуточных тензоров |
| 9B | 18,82 | 19,31 | 38,13 | Полный BF16 вес превышает VRAM |
| 27B | 54,71 | 55,56 | 110,27 | Пара превышает доступный диск, полный вес превышает VRAM |

На момент подготовки было свободно около 70 ГБ диска и 14 ГиБ VRAM. Размер файла и пиковая память CUDA различаются. Практическая проверка относится только к выбранной паре 0.8B. [Линейка T-Decision](https://huggingface.co/collections/t-tech/t-decision-1) · [Линейка Qwen](https://huggingface.co/Qwen).
