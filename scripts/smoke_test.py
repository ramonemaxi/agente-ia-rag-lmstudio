import os
import asyncio
import httpx

BACKEND = os.environ.get("BACKEND_BASE_URL", "http://localhost:8000")


async def main():
    async with httpx.AsyncClient(timeout=60) as client:
        # Ingest sample file
        sample_path = os.path.join(os.path.dirname(__file__), "..", "examples", "sample.txt")
        sample_path = os.path.abspath(sample_path)
        if not os.path.isfile(sample_path):
            print(f"Sample file not found at {sample_path}")
            return
        print("Ingesting sample.txt ...")
        with open(sample_path, "rb") as f:
            files = {"file": ("sample.txt", f, "text/plain")}
            r = await client.post(f"{BACKEND}/api/ingest", files=files)
            r.raise_for_status()
            print("Ingest response:", r.json())

        # Set extra prompt
        print("Setting extra prompt ...")
        r = await client.post(f"{BACKEND}/api/prompt", json={"prompt": "Sé preciso y cita pasajes relevantes si es útil."})
        r.raise_for_status()
        print("Prompt save response:", r.json())

        # Send chat message
        print("Sending chat message ...")
        r = await client.post(
            f"{BACKEND}/api/chat",
            json={
                "message": "¿Qué información principal contiene el documento de ejemplo?",
                "top_k": 3,
                "temperature": 0.2,
                "max_tokens": 256,
            },
        )
        r.raise_for_status()
        data = r.json()
        print("Chat response session:", data.get("session_id"))
        print("Reply:\n", data.get("reply"))
        ctx = data.get("context_used", [])
        print(f"Context used ({len(ctx)} chunks):")
        for i, c in enumerate(ctx, 1):
            print(f"  {i}. score={c['score']:.3f} text={c['text'][:80].replace('\n',' ')}...")


if __name__ == "__main__":
    asyncio.run(main())
