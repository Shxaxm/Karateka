from fastapi import FastAPI
import hackarate_assess

app = FastAPI()

@app.get("/")
def home():
    return {"status": "Hackarate AI running"}

@app.post("/assess_move")
def assess_move(data: dict):
    result = hackarate_assess.evaluate(data)
    return {"accuracy": result}