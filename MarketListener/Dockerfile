FROM python:3.13

WORKDIR /usr/src/app

COPY requirements.txt ./

ENTRYPOINT ["python","marketListener.py"]

COPY . .

RUN python -m pip install -r requirements.txt
