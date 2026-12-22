from fastapi import FastAPI

demo_app=FastAPI()

@demo_app.get("/health")
def health():
    return {"status":"OK"}