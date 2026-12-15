# Финальный проект. Поисковая система на VK MARCO

**Kaggle:** zhanslubabieva

**Public nDCG@10:** 0.65549

## Решение

Предобученная модель BAAI/bge-reranker-v2-m3 в режиме zero-shot.
Веса автоматически загружаются с [Hugging Face](https://huggingface.co/BAAI/bge-reranker-v2-m3).

## Запуск

Скачать данные соревнования и распаковать в папку `data`.

    pip install -r requirements.txt
    python solution.py --submission_file=submission.csv ./data

## Ресурсы

- GPU: NVIDIA Tesla T4 ×2.
- Оперативная память: рекомендуется 16 ГБ.
- Время выполнения: ориентировочно 15–25 минут.
- Для загрузки весов необходим доступ к интернету.
  
