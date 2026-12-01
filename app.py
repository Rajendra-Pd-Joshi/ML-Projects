from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ml_project.pipeline.predict_pipeline import CustomData, PredictPipeline

app = FastAPI(title="Student Math Score Predictor")
templates = Jinja2Templates(directory="templates")


class StudentInput(BaseModel):
    gender: str
    race_ethnicity: str
    parental_level_of_education: str
    lunch: str
    test_preparation_course: str
    reading_score: int
    writing_score: int


# Web page: show the empty form
@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "home.html", {"results": None})


# Web page: receive the form, predict, show the result on the same page
@app.post("/predictdata")
def predict_datapoint(
    request: Request,
    gender: str = Form(...),
    race_ethnicity: str = Form(...),
    parental_level_of_education: str = Form(...),
    lunch: str = Form(...),
    test_preparation_course: str = Form(...),
    reading_score: int = Form(...),
    writing_score: int = Form(...),
):
    data = CustomData(
        gender=gender,
        race_ethnicity=race_ethnicity,
        parental_level_of_education=parental_level_of_education,
        lunch=lunch,
        test_preparation_course=test_preparation_course,
        reading_score=reading_score,
        writing_score=writing_score,
    )

    pred_df = data.get_data_as_data_frame()

    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)

    return templates.TemplateResponse(
        request, "home.html", {"results": round(float(results[0]), 2)}
    )


# JSON API (same as before)
@app.post("/predict")
def predict(student: StudentInput):
    data = CustomData(
        gender=student.gender,
        race_ethnicity=student.race_ethnicity,
        parental_level_of_education=student.parental_level_of_education,
        lunch=student.lunch,
        test_preparation_course=student.test_preparation_course,
        reading_score=student.reading_score,
        writing_score=student.writing_score,
    )

    pred_df = data.get_data_as_data_frame()

    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)

    return {"predicted_math_score": float(results[0])}