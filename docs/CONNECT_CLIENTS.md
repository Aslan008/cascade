# Подключение клиентов к «Каскаду»

Сервер kaskad-run поднимает **OpenAI-совместимый API** на
`http://localhost:8080/v1`. Любой инструмент, умеющий говорить с OpenAI API
(или с локальным llama.cpp/Ollama-эндпоинтом), подключается сюда.

Общие параметры:

| Поле | Значение |
|---|---|
| Base URL / API endpoint | `http://localhost:8080/v1` |
| API key | любой непустой (напр. `sk-local`) — сервер его игнорирует |
| Model name | любое (сервер отвечает загруженной моделью); для клиентов, которым важно имя — `qwen3.6-27b` |
| Chat / Completions | `/v1/chat/completions`, `/v1/completions` |
| Streaming | поддерживается (`"stream": true`) |
| Tools / function calling | да (родной шаблон Qwen3.6), проверено с Argent |

Сначала запустите сервер (окно держать открытым):
```powershell
powershell -ExecutionPolicy Bypass -File configs\run_for_argent.ps1
# или: python src\kaskad-run.py --profile chat --model "D:\kaskad-turbo\Qwen3.6-27B-turbo-imx-mtp.gguf"
```

## Argent
`/provider` → `koboldcpp` → URL `http://localhost:8080/v1`. Имя модели —
`qwen3.6-27b` (Argent по имени определяет категорию «large»). Подробности —
в ответе выше по треду; лаунчер `configs\run_for_argent.ps1`.

## SillyTavern
API → **Chat Completion** → Custom (OpenAI-compatible).
- Custom Endpoint: `http://localhost:8080/v1`
- API Key: `sk-local`
- Model: `qwen3.6-27b`
Профиль `chat` уже ставит рекомендованные Qwen3.6 сэмплеры (temp 0.6, top-p
0.95, top-k 20, presence 1.5); в SillyTavern можно оставить дефолт или
переопределить — параметры запроса имеют приоритет.

## Open WebUI
Settings → Connections → OpenAI API:
- API Base URL: `http://localhost:8080/v1`
- API Key: `sk-local`
Модель появится в списке автоматически (`/v1/models`).

## IDE-плагины (Continue, Cline, Aider и пр.)
Continue (`config.json`):
```json
{ "models": [{
  "title": "Kaskad Qwen3.6-27B",
  "provider": "openai",
  "model": "qwen3.6-27b",
  "apiBase": "http://localhost:8080/v1",
  "apiKey": "sk-local"
}]}
```
Aider: `aider --openai-api-base http://localhost:8080/v1 --openai-api-key sk-local --model openai/qwen3.6-27b`

## Прямой curl (проверка)
```powershell
curl http://localhost:8080/v1/chat/completions -H "Content-Type: application/json" `
  -d '{\"model\":\"qwen3.6-27b\",\"messages\":[{\"role\":\"user\",\"content\":\"привет\"}]}'
```

## Если что-то не работает
1. `python src\kaskad-doctor.py` — проверка окружения (CUDA-сборка, VRAM,
   питание, sysmem fallback).
2. Сервер жив? `curl http://localhost:8080/health` → `{"status":"ok"}`.
3. Порт занят другим сервером? В kaskad-run флаг `--port <N>`.
4. Медленно / OOM на длинном контексте? Уменьшите `--ctx` (раскладка
   пересчитается автоматически).
