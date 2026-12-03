# Видеоряд

1920×1080, 30 кадров/с, 9 794 кадра. Оригиналы иллюстраций находятся в assets. Векторная графика строится на Python 3.13 и Pillow 11.1, кодируется FFmpeg. Стандартные шрифты Segoe UI под Windows или DejaVu Sans под Linux.

~~~text
python video/cold-start/render.py preview
python video/cold-start/render.py render --encoder h264_nvenc
~~~

При отсутствии NVENC опустите параметр encoder для режима libx264. Параметры timing и output переопределяют источник тайминга и конечный путь. По умолчанию кадры проверки записываются в results/cold-start-video/preview, а беззвучный видеоряд — в results/cold-start-video/silent.mp4.

Тайминг берётся из timing.json. Каждый речевой такт открывает очередной смысловой элемент. Появление отметки 500 меток в тайваньской сцене внутри одного речевого такта приближено по относительному положению фразы. В сценах с кривыми отрезки соединяют измеренные точки дискретных сеток. Анимации пар и калибровки помечены как схемы.

- Тайваньские кривые, поточечные интервалы и совместная полоса. [Метрики](../../public/cold-start/learning/metrics.csv) · [Полоса](../../public/cold-start/learning/crossover.csv)
- Южная Германия. [Кривые](../../public/cold-start/external/curve.csv) · [Парные эффекты](../../public/cold-start/external/paired_deltas.csv)
- Аудит срока SBA. [Метрики](../../public/cold-start/oot/audit/metrics.csv) · [Парная абляция](../../public/cold-start/oot/audit/paired_deltas.csv)
- Новая временная когорта SBA. [Метрики](../../public/cold-start/replication/metrics.csv) · [Контрасты](../../public/cold-start/replication/paired.csv)
