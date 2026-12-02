from fastapi import FastAPI, UploadFile, HTTPException
from project import pdf_to_json
from mlmodel import predict_data, load_ml_model

tfid, tfd_MLP, X_train_tfid, X_train, df = load_ml_model()

app = FastAPI()


@app.get("/")
def greet():
    return "Hello to Job finder"


@app.post("/uploadfile")
async def upload_file_output(file: UploadFile):  # the upload arrives as a file object, its content is read as bytes below
    if file.content_type != "application/pdf":  # only PDF files are accepted
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type {file.content_type.split('/')[1]}. Please upload in Pdf format",
        )  # 400 with the received file type when the upload is not a PDF
    reader = await file.read()  # raw bytes of the uploaded PDF
    try:
        result = pdf_to_json(reader)
        predict = predict_data(
            result["skills"], tfid, tfd_MLP, X_train_tfid, X_train, df
        )  # skills of the parsed CV are the input of the job prediction
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error processing pdf: {e}"
        )  # 500 with the exception text when parsing or prediction fails
    # parsed profile and predicted jobs
    response = {"Profile": result, "Job": predict}
    return response
