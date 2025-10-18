# Agente IA · LM Studio + RAG (TXT)

Este proyecto monta un agente conversacional que usa un modelo local servido por LM Studio (API OpenAI‑compatible) y un RAG sencillo (TF‑IDF + similitud coseno) alimentado con documentos `.txt`.

Incluye:
- Backend FastAPI con endpoints para chatear, ingerir .txt, definir prompt adicional, listar sesiones y mensajes.
- Dashboard web simple (estático) para conversar, subir documentos, configurar prompt y ver el historial.
- Persistencia en SQLite (archivo `agente.db` por defecto).

## Requisitos
- Python 3.11+
- LM Studio ejecutándose en la misma red con la API habilitada (por defecto `http://localhost:1234/v1`).

## Instalación
```bash
python -m venv .venv
. .venv/bin/activate  # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Variables de entorno
- `LM_BASE_URL` (opcional): URL base de la API OpenAI‑compatible de LM Studio. Por defecto `http://localhost:1234/v1`.
- `LM_MODEL` (opcional): nombre del modelo configurado en LM Studio. Por defecto `local`.
- `LM_API_KEY` (opcional): token si tu instancia lo requiere (LM Studio normalmente no lo exige).
- `AGENTE_DB_PATH` (opcional): ruta del archivo SQLite. Por defecto `agente.db` en el directorio de trabajo.

## Ejecutar el servidor
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Luego abre el dashboard en tu navegador:
- http://localhost:8000

## Flujo básico desde el dashboard
1. Opcional: Escribe un "Prompt adicional" y presiona Guardar.
2. Sube uno o más `.txt` en la sección Documentos.
3. Ve a la sección Chat, escribe un mensaje y envíalo.
4. Observa la respuesta del agente y el listado de conversaciones a la izquierda.

## Endpoints principales
- `POST /api/ingest`: ingesta de un `.txt` vía multipart (campo `file`).
- `GET /api/docs`: listado de documentos ingeridos.
- `GET /api/prompt`: obtener prompt adicional guardado.
- `POST /api/prompt`: guardar prompt adicional `{ "prompt": "..." }`.
- `GET /api/sessions`: listado de sesiones.
- `GET /api/sessions/{id}/messages`: mensajes de una sesión.
- `POST /api/chat`: enviar mensaje `{ message, session_id? }` y obtener respuesta.

## Cómo funciona el RAG
- Se trocean los `.txt` en chunks (~800 caracteres) y se indexan con TF‑IDF.
- En cada pregunta, se recuperan los `top_k` chunks más relevantes por similitud coseno y se pasan como contexto al modelo (mensajes `system`).

## Script de Smoke Test
Con el servidor corriendo en `http://localhost:8000`, puedes ejecutar:
```bash
python scripts/smoke_test.py
```
El script:
- Ingiere `examples/sample.txt`.
- Ajusta un prompt adicional.
- Envía un mensaje al chat.
- Muestra por consola la sesión creada y la respuesta del agente.

Configura la URL base del backend si fuera necesario:
```bash
BACKEND_BASE_URL=http://localhost:8001 python scripts/smoke_test.py
```

## Notas
- Este proyecto usa un índice en memoria; si reinicias el servidor, el índice se reconstruye a partir de SQLite automáticamente.
- Para modelos en LM Studio, asegúrate de tener un modelo cargado y el endpoint OpenAI activo (Settings → Developer → Enable local server). El puerto por defecto es 1234.

## Licencia
MIT


---

## Modo Administrador (Takeover) y Cliente Embebible

Se añadió soporte para que un administrador tome una sesión desde el dashboard y responda directamente al cliente. Cuando una sesión está tomada por admin, el LM deja de responder automáticamente.

### Endpoints adicionales
- `GET /api/sessions/{id}`: devuelve metadatos de la sesión `{ id, title, created_at, taken_by_admin }`.
- `POST /api/sessions/{id}/takeover` con cuerpo `{ "taken": true|false }`: marca o desmarca la sesión como tomada por admin. Respuesta: `{ ok, taken_by_admin }`.
- `POST /api/chat` ahora acepta `from_admin` (bool). Si `true`, el mensaje se guarda con rol `admin`, la sesión se marca como tomada y NO se invoca al LM. La respuesta incluye `taken_by_admin`.

### Dashboard (administrador)
- En la sección Chat verás un indicador de estado (libre/tomada) y un botón "Tomar/Liberar".
- Al escribir desde el dashboard, el mensaje se envía como admin (`from_admin=true`), se marca la sesión como tomada y el LM no responde. Puedes liberar la sesión cuando quieras.
- En la lista de conversaciones se muestra una pill “tomada” para sesiones ocupadas por admin.

### Cliente embebible
Se incluye un HTML liviano en `static/client.html` para embeber en la web del cliente (por ejemplo en un `<iframe>`):
- Mantiene `session_id` en `localStorage` por navegador/visitante.
- Usa `/api/chat` del backend; si la sesión queda `taken_by_admin`, no se espera respuesta del LM y el cliente verá los mensajes del admin por "polling" al historial.
- Actualiza badges de estado con el `taken_by_admin`.

Cómo usarlo:
1. Opción simple: servir `client.html` directamente desde el mismo backend (http://TU_BACKEND:8000/client.html) en un `<iframe>` en la web del cliente.
2. Opción copiar/hostear: copiar `static/client.html` al sitio del cliente. Si se hospeda en otro dominio, edita las llamadas `fetch('/api/...')` en `client.html` para apuntar a la URL absoluta del backend (ej: `fetch('https://tu-backend/api/chat', ...)`). El backend ya permite CORS amplio.

### Flujo multiusuario concurrente
- Cada navegador/visitante crea/usa su `session_id` único. Varias sesiones pueden conversar simultáneamente.
- El admin ve todas las sesiones y puede tomar/liberar cualquier sesión en tiempo real. Si una sesión está tomada, el LM no responde a esa sesión hasta que el admin la libere.

### Resumen de roles y almacenamiento
- Los mensajes se guardan con roles: `user`, `assistant`, `admin`.
- Al construir el prompt del LM, solo se pasan roles `user`, `assistant`, `system` (los mensajes `admin` no se envían al modelo, sirven para chat humano con el cliente).

### Paso a paso de interconexión
1. Cliente (browser del usuario):
   - Envía `POST /api/chat` con `{ message, session_id? }`. El backend crea una sesión si no existe y responde con `{ session_id, reply, taken_by_admin }`.
   - Si `taken_by_admin` es `true`, la respuesta del `LM` es vacía y el cliente deberá leer nuevos mensajes vía `GET /api/sessions/{id}/messages` periódicamente.
2. Backend:
   - Recupera contexto de TXT (TF‑IDF) y consulta LM Studio si la sesión no está tomada.
   - Persiste mensajes y sesiones en SQLite.
3. Dashboard (admin):
   - Lista sesiones y su estado; permite tomar/liberar (`/api/sessions/{id}/takeover`).
   - Al enviar desde el dashboard, usa `from_admin=true` y no se invoca al LM.

