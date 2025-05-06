#!/bin/bash

echo "Waiting for Kafka broker at broker:29092 to be ready..."

while ! nc -z broker 29092; do
  echo "Kafka not ready, sleeping..."
  sleep 2
done

echo "Kafka is up!"

curl -X POST -H "Content-Type: application/json" --data @/download-jdbc/jdbc-config.json http://connect:8083/connectors
