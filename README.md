# OVOSHI Server (FastAPI + YOLO) — Render deploy

Это отдельная папка, которую можно закинуть в новую GitHub-репу и задеплоить на Render как Docker Web Service.

## Что внутри

- `app.py` — FastAPI API (`/upload-image`, `/check-result`, `/ping`, YOLO endpoints)
- `inference.py` — YOLO-инференс + логика `YES/NO`
- `weights/best.pt` — веса модели (можно заменить своими)
- `Dockerfile`, `requirements.txt`

## Как запустить локально

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 7860
```

Проверка:
- `GET /health`
- `GET /docs`

## Как деплоить на Render (Docker)

1) Создай новую репу на GitHub (например `ovoshi-server`).
2) Скопируй содержимое этой папки `render_server/` в корень новой репы.
3) Render → `New` → `Web Service` → `Deploy from Git` → выбери репу.
4) Runtime: **Docker**
5) Health check path: `/health`
6) Дождись deploy → получишь URL: `https://<name>.onrender.com`

Важно:
- Render задаёт порт в переменной `PORT`; `Dockerfile` уже запускает uvicorn на `${PORT:-7860}`.
- На free-тарифе возможен “сон” сервиса → cold start задержки (плохо для 1 Гц).

## Тест запроса (raw JPEG)

```powershell
curl.exe -X POST "https://<name>.onrender.com/upload-image?conf=0.25&imgsz=640&open_seconds=2" `
  -H "Content-Type: image/jpeg" `
  --data-binary "@photo.jpg"

Invoke-WebRequest "https://<name>.onrender.com/check-result"
```

