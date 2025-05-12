FROM python:3.11

WORKDIR /usr/src/app

COPY requirements.txt ./

ENTRYPOINT ["python","messageHandler.py"]

COPY . .

RUN pip install -r requirements.txt
